/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Hot-swappable PUSCH channel estimator: the gNB side.
//
// Built as libchest_hotswap.so and loaded by the gNB with
// --loader.chest.shlibversion _hotswap (see chest_load.c).
//
// The whole interface to the outside is two files in the hot-swap folder:
//
//   active        written by the MCP server: the file name of the estimator
//                 library to run, e.g. "ls.3f2a9c1b77d0.so". Empty or missing
//                 means OAI's own estimator.
//   status.json   written here once per second: what runs, how often it was
//                 called and how long a call takes.
//
// A background thread follows `active`. On a change it loads the library and
// stores its function in one atomic pointer; the PUSCH receiver reads that
// pointer for every call, so the switch happens between two calls.

#include "chest_plugin.h"

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// Scales that make the output and the noise power match OAI's own estimator.
#define LS_SCALE (1.0f / 32768)
#define NOISE_SCALE 0.5f  // OAI's noise power is half the noise power of one pilot

#define RING 1024         // call times kept for the percentiles
#define POLL_US 250000    // how often `active` is read

static char hotswap_dir[512];
static _Atomic(chest_fn_t) estimator;   // NULL: OAI's own estimator
static atomic_ulong calls;              // calls since the last switch
static uint32_t call_ns[RING];          // their times, most recent RING

static char active[128];                // content of `active` we acted on last
static char loaded[128];                // library that is running ("" = default)
static char error[256];

chest_fn_t chest_get(void)
{
    return atomic_load(&estimator);
}

void chest_record(uint64_t ns)
{
    call_ns[atomic_fetch_add(&calls, 1) % RING] = ns;
}

void chest_estimate(chest_fn_t fn, const int16_t *pilot, const int16_t *rx, int k0, int fft_size, int n_prb, int16_t *h, int *max_ch,
                    uint64_t *noise_amp2, int *nest_count)
{
    if (n_prb < 1 || n_prb > 273)
        return;
    const int n_pilots = 6 * n_prb;
    float z[2 * n_pilots], h_float[4 * n_pilots];

    // Least squares on every pilot: z = rx * pilot (the pilot is conjugated already).
    for (int m = 0; m < n_pilots; m++) {
        const int16_t *p = &pilot[2 * m], *y = &rx[2 * ((k0 + 2 * m) % fft_size)];
        z[2 * m] = (p[0] * y[0] - p[1] * y[1]) * LS_SCALE;
        z[2 * m + 1] = (p[0] * y[1] + p[1] * y[0]) * LS_SCALE;
    }

    fn(z, h_float, n_prb);

    // Back to the gNB's int16, clipped.
    int largest = 0;
    for (int i = 0; i < 4 * n_pilots; i++) {
        const float value = isfinite(h_float[i]) ? h_float[i] : 0.0f;
        h[i] = (int16_t)lrintf(fminf(fmaxf(value, -32767.0f), 32767.0f));
        largest = abs(h[i]) > largest ? abs(h[i]) : largest;
    }
    *max_ch = largest;

    // Noise power from the pilots alone: z[m - 1] - 2 z[m] + z[m + 1] is zero for a
    // channel that changes linearly over three pilots, so what remains is noise
    // (with 6 times its power). This does not depend on the estimator, so every
    // candidate is measured against the same SNR.
    float difference = 0;
    for (int m = 1; m + 1 < n_pilots; m++) {
        const float re = z[2 * m - 2] - 2 * z[2 * m] + z[2 * m + 2], im = z[2 * m - 1] - 2 * z[2 * m + 1] + z[2 * m + 3];
        difference += re * re + im * im;
    }
    const int count = 2 * n_pilots;  // OAI counts two samples per pilot
    *noise_amp2 += (uint64_t)(NOISE_SCALE * difference / (6 * (n_pilots - 2)) * count);
    *nest_count += count;
}

// Act on a new content of `active`.
static void swap_to(const char *library)
{
    chest_fn_t fn = NULL;
    if (*library) {
        char path[700];
        snprintf(path, sizeof(path), "%s/%s", hotswap_dir, library);
        // Libraries are never closed again: a call may still be running in the old one.
        void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        fn = lib ? (chest_fn_t)dlsym(lib, CHEST_SYMBOL) : NULL;
        if (!fn) {  // keep what is running
            snprintf(error, sizeof(error), "cannot load %s", library);
            return;
        }
    }
    atomic_store(&estimator, fn);
    atomic_store(&calls, 0);
    snprintf(loaded, sizeof(loaded), "%s", library);
    error[0] = 0;
    printf("[chest] channel estimator: %s\n", *library ? library : "default");
}

static int compare_ns(const void *a, const void *b)
{
    return (*(const uint32_t *)a > *(const uint32_t *)b) - (*(const uint32_t *)a < *(const uint32_t *)b);
}

static void write_status(void)
{
    static uint32_t sorted[RING];
    const unsigned long count = atomic_load(&calls);
    const int n = count < RING ? count : RING;
    memcpy(sorted, call_ns, sizeof(sorted));
    qsort(sorted, n, sizeof(uint32_t), compare_ns);

    char name[128] = "default";  // "ls.3f2a9c1b77d0.so" -> "ls"
    if (*loaded)
        snprintf(name, sizeof(name), "%.*s", (int)strcspn(loaded, "."), loaded);

    char tmp[600], path[600];
    snprintf(tmp, sizeof(tmp), "%s/status.json.tmp", hotswap_dir);
    snprintf(path, sizeof(path), "%s/status.json", hotswap_dir);
    FILE *file = fopen(tmp, "w");
    if (!file)
        return;
    fprintf(file, "{\"active\": \"%s\", \"calls\": %lu, \"p50_us\": %.1f, \"p99_us\": %.1f, \"error\": \"%s\"}\n", name, count,
            n ? sorted[n / 2] / 1e3 : 0.0, n ? sorted[(n * 99) / 100] / 1e3 : 0.0, error);
    fclose(file);
    rename(tmp, path);  // readers never see a half-written file
}

static void *follow_active(void *arg)
{
    char path[600];
    snprintf(path, sizeof(path), "%s/active", hotswap_dir);
    for (int tick = 0;; tick++) {
        char library[128] = "";
        FILE *file = fopen(path, "r");
        if (file) {
            if (fgets(library, sizeof(library), file))
                library[strcspn(library, "\r\n")] = 0;
            fclose(file);
        }
        if (strcmp(library, active)) {
            snprintf(active, sizeof(active), "%s", library);
            swap_to(library);
        }
        if (tick % 4 == 0)
            write_status();
        usleep(POLL_US);
    }
    return NULL;
}

int chest_init(const char *dir)
{
    // The folder may appear later (the MCP server creates it): a missing `active` is the default.
    snprintf(hotswap_dir, sizeof(hotswap_dir), "%s", dir);
    pthread_t thread;
    if (pthread_create(&thread, NULL, follow_active, NULL) == 0)
        pthread_detach(thread);
    printf("[chest] following %s/active\n", hotswap_dir);
    return 0;
}
