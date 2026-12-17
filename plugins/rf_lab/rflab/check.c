/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Offline check of a candidate channel estimator, before it may go live.
//
//   check <estimator.so> output    finite output and estimation error on synthetic
//                                  channels at several PRB counts. Build this file
//                                  and the estimator with -fsanitize=address: the
//                                  buffers have exactly the contract's size, so any
//                                  access outside them aborts the run.
//   check <estimator.so> latency   p50 / p99 of 1000 calls at the largest PRB count,
//                                  best of three runs.
//
// Prints one JSON object and exits with 0 (pass) or 1 (fail).

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*chest_fn_t)(const float *z, float *h, int n_prb);

#define NUM_SIZES 6
static const int sizes[NUM_SIZES] = {1, 4, 24, 51, 106, 273};  // the last is the contract's maximum
#define NUM_TAPS 4
#define MAX_DELAY 60.0       // samples of a 2048-point FFT, well inside the cyclic prefix
#define SCALE 512.0          // z is at the gNB's fixed-point scale, not unit power
#define SNR_DB 20.0
#define NUM_CHANNELS 20
#define MARGIN_DB 3.0        // allowed loss against least squares with linear interpolation
#define NUM_CALLS 1000

static uint32_t rng_state = 1;
static double uniform(void)  // in (0, 1)
{
    rng_state = rng_state * 1664525u + 1013904223u;
    return (rng_state + 1.0) / 4294967297.0;
}
static double gaussian(void)
{
    return sqrt(-2.0 * log(uniform())) * cos(2.0 * M_PI * uniform());
}

// True channel on all subcarriers and the noisy LS estimates on the pilots.
static void draw_channel(int n_prb, float *h_true, float *z)
{
    double gain_re[NUM_TAPS], gain_im[NUM_TAPS], delay[NUM_TAPS];
    for (int i = 0; i < NUM_TAPS; i++) {
        gain_re[i] = gaussian() * sqrt(0.5 / NUM_TAPS);
        gain_im[i] = gaussian() * sqrt(0.5 / NUM_TAPS);
        delay[i] = uniform() * MAX_DELAY;
    }
    for (int k = 0; k < 12 * n_prb; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < NUM_TAPS; i++) {
            const double phase = -2.0 * M_PI * k * delay[i] / 2048.0;
            re += gain_re[i] * cos(phase) - gain_im[i] * sin(phase);
            im += gain_re[i] * sin(phase) + gain_im[i] * cos(phase);
        }
        h_true[2 * k] = SCALE * re;
        h_true[2 * k + 1] = SCALE * im;
    }
    const double sigma = SCALE * sqrt(0.5 * pow(10.0, -SNR_DB / 10.0));
    for (int m = 0; m < 6 * n_prb; m++) {
        z[2 * m] = h_true[4 * m] + sigma * gaussian();
        z[2 * m + 1] = h_true[4 * m + 1] + sigma * gaussian();
    }
}

// The baseline every candidate is compared with (same as estimators/ls.c).
static void least_squares(const float *z, float *h, int n_prb)
{
    const int n_pilots = 6 * n_prb;
    for (int m = 0; m < n_pilots; m++) {
        const int next = (m + 1 < n_pilots) ? m + 1 : m;
        h[4 * m] = z[2 * m];
        h[4 * m + 1] = z[2 * m + 1];
        h[4 * m + 2] = 0.5f * (z[2 * m] + z[2 * next]);
        h[4 * m + 3] = 0.5f * (z[2 * m + 1] + z[2 * next + 1]);
    }
}

static double squared_error(const float *a, const float *b, int n)
{
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += (double)(a[i] - b[i]) * (a[i] - b[i]);
    return sum;
}

static int check_output(chest_fn_t estimator)
{
    const char *reason = "";
    char nmse_json[512] = "";
    for (int s = 0; s < NUM_SIZES; s++) {
        const int n_prb = sizes[s], n_out = 24 * n_prb;
        // Exactly the contract's sizes, each its own allocation.
        float *z = malloc(sizeof(float) * 12 * n_prb);
        float *h = malloc(sizeof(float) * n_out);
        float *h_true = malloc(sizeof(float) * n_out);
        float *h_ls = malloc(sizeof(float) * n_out);
        double error = 0, error_ls = 0, power = 0;
        for (int c = 0; c < NUM_CHANNELS; c++) {
            draw_channel(n_prb, h_true, z);
            for (int i = 0; i < n_out; i++)
                h[i] = NAN;  // an estimator that skips a subcarrier fails the finite check
            estimator(z, h, n_prb);
            least_squares(z, h_ls, n_prb);
            for (int i = 0; i < n_out; i++)
                if (!isfinite(h[i]))
                    reason = "output is not finite on every subcarrier";
            error += squared_error(h, h_true, n_out);
            error_ls += squared_error(h_ls, h_true, n_out);
            for (int i = 0; i < n_out; i++)
                power += (double)h_true[i] * h_true[i];
        }
        // Silence: all-zero pilots must not produce NaN or infinity.
        memset(z, 0, sizeof(float) * 12 * n_prb);
        estimator(z, h, n_prb);
        for (int i = 0; i < n_out; i++)
            if (!isfinite(h[i]))
                reason = "output is not finite for an all-zero input";
        const double nmse_db = 10.0 * log10(error / power);
        const double ls_db = 10.0 * log10(error_ls / power);
        if (!*reason && !(nmse_db <= ls_db + MARGIN_DB))
            reason = "estimation error is more than 3 dB worse than least squares";
        snprintf(nmse_json + strlen(nmse_json), sizeof(nmse_json) - strlen(nmse_json), "%s\"%d\": %.2f",
                 s ? ", " : "", n_prb, isfinite(nmse_db) ? nmse_db : 999.0);
        free(z), free(h), free(h_true), free(h_ls);
    }
    printf("{\"ok\": %s, \"nmse_db\": {%s}, \"reason\": \"%s\"}\n", *reason ? "false" : "true", nmse_json, reason);
    return *reason ? 1 : 0;
}

static int compare_double(const void *a, const void *b)
{
    return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b);
}

static int check_latency(chest_fn_t estimator)
{
    const int n_prb = sizes[NUM_SIZES - 1];
    float *z = malloc(sizeof(float) * 12 * n_prb);
    float *h = malloc(sizeof(float) * 24 * n_prb);
    float *h_true = malloc(sizeof(float) * 24 * n_prb);
    static double us[NUM_CALLS];
    draw_channel(n_prb, h_true, z);
    // The gNB and other processes share this machine and may interrupt a run. We
    // measure CPU time, which excludes the time this thread was not running, and
    // take the best of three runs, the one that was disturbed the least.
    double p50 = 0, p99 = INFINITY;
    for (int run = 0; run < 3; run++) {
        for (int i = -NUM_CALLS; i < NUM_CALLS; i++) {  // the first half is warm-up
            struct timespec start, end;
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &start);
            estimator(z, h, n_prb);
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end);
            if (i >= 0)
                us[i] = (end.tv_sec - start.tv_sec) * 1e6 + (end.tv_nsec - start.tv_nsec) * 1e-3;
        }
        qsort(us, NUM_CALLS, sizeof(double), compare_double);
        if (us[NUM_CALLS * 99 / 100] < p99)
            p50 = us[NUM_CALLS / 2], p99 = us[NUM_CALLS * 99 / 100];
    }
    printf("{\"ok\": true, \"p50_us\": %.2f, \"p99_us\": %.2f, \"n_prb\": %d}\n", p50, p99, n_prb);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: check <estimator.so> output|latency\n");
        return 2;
    }
    void *lib = dlopen(argv[1], RTLD_NOW);
    chest_fn_t estimator = lib ? (chest_fn_t)dlsym(lib, "channel_estimator") : NULL;
    if (!estimator) {
        printf("{\"ok\": false, \"reason\": \"cannot load channel_estimator: %s\"}\n", dlerror());
        return 1;
    }
    return strcmp(argv[2], "latency") ? check_output(estimator) : check_latency(estimator);
}
