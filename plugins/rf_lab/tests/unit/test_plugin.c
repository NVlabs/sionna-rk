/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// The gNB side of the hot-swap, without a gNB: test_plugin <hotswap dir> <ls.so>
// Built and run by test_plugin.py, so that pytest picks it up. Prints "ok" if all asserts hold.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../../src/chest_plugin.h"

static char dir[512];

static void write_active(const char *library)
{
    char path[600];
    snprintf(path, sizeof(path), "%s/active", dir);
    FILE *file = fopen(path, "w");
    fprintf(file, "%s\n", library);
    fclose(file);
}

// Waits for status.json to contain `text` (the plugin writes it once per second).
static int status_has(const char *text)
{
    char path[600], status[1024];
    snprintf(path, sizeof(path), "%s/status.json", dir);
    for (int i = 0; i < 30; i++) {
        usleep(100000);
        FILE *file = fopen(path, "r");
        if (!file)
            continue;
        const size_t n = fread(status, 1, sizeof(status) - 1, file);
        fclose(file);
        status[n] = 0;
        if (strstr(status, text))
            return 1;
    }
    printf("status.json never contained %s; last: %s\n", text, status);
    return 0;
}

// The glue between the gNB's int16 buffers and an estimator's floats.
static void identity_on_pilots(const float *z, float *h, int n_prb)
{
    for (int m = 0; m < 6 * n_prb; m++) {
        h[4 * m] = h[4 * m + 2] = z[2 * m];
        h[4 * m + 1] = h[4 * m + 3] = z[2 * m + 1];
    }
}

static void not_a_number(const float *z, float *h, int n_prb)
{
    for (int i = 0; i < 24 * n_prb; i++)
        h[i] = (z[0] - z[0]) / (z[0] - z[0]);
}

static void test_estimate(void)
{
    enum { FFT = 16, K0 = 10 };  // the 12 subcarriers of 1 PRB wrap around the FFT size
    int16_t pilot[12], rx[2 * FFT], h[24];
    int max_ch = 0, nest_count = 0;
    uint64_t noise_amp2 = 0;

    // A flat channel: rx = 1000 * conj(pilot) / |pilot| on every subcarrier.
    for (int m = 0; m < 6; m++)
        pilot[2 * m] = 0, pilot[2 * m + 1] = 16384;  // pilot = j
    for (int k = 0; k < FFT; k++)
        rx[2 * k] = 0, rx[2 * k + 1] = -1000;        // rx = -1000j, so pilot * rx is real and positive
    chest_estimate(identity_on_pilots, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    assert(h[0] > 0 && h[1] == 0);
    for (int k = 1; k < 12; k++)
        assert(h[2 * k] == h[0] && h[2 * k + 1] == 0);
    assert(max_ch == h[0] && noise_amp2 == 0 && nest_count == 12);

    // Twice the signal gives twice the estimate: the scale is fixed.
    const int flat = h[0];
    for (int k = 0; k < FFT; k++)
        rx[2 * k + 1] = -2000;
    chest_estimate(identity_on_pilots, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    assert(h[0] == 2 * flat && nest_count == 24);

    // Pilot m is read from subcarrier (K0 + 2m) mod FFT: mark pilot 4, which wraps to subcarrier 2.
    rx[2 * 2 + 1] = -3000;
    noise_amp2 = 0;
    chest_estimate(identity_on_pilots, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    assert(h[2 * 8] == 3 * flat && h[2 * 9] == 3 * flat && h[2 * 6] == 2 * flat && h[2 * 10] == 2 * flat);
    assert(max_ch == 3 * flat);
    // Pilots that differ from their neighbors count as noise.
    assert(noise_amp2 > 0);

    // A channel that changes linearly over frequency is not noise ...
    for (int k = 0; k < FFT; k++)
        rx[2 * k + 1] = -1000 - 100 * ((k + FFT - K0) % FFT);
    noise_amp2 = 0;
    chest_estimate(identity_on_pilots, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    assert(noise_amp2 == 0);
    // ... but a pilot that sticks out of the line is.
    rx[2 * ((K0 + 4) % FFT) + 1] -= 300;
    chest_estimate(identity_on_pilots, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    assert(noise_amp2 > 0);

    // An estimator that returns NaN gives a zero channel, not garbage.
    chest_estimate(not_a_number, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    for (int i = 0; i < 24; i++)
        assert(h[i] == 0);
    assert(max_ch == 0);

    // Values beyond int16 are clipped, not wrapped.
    for (int k = 0; k < FFT; k++)
        rx[2 * k + 1] = -32768;
    for (int m = 0; m < 6; m++)
        pilot[2 * m + 1] = 32767;
    chest_estimate(identity_on_pilots, pilot, rx, K0, FFT, 1, h, &max_ch, &noise_amp2, &nest_count);
    for (int k = 0; k < 12; k++)
        assert(h[2 * k] > 0);
}

int main(int argc, char **argv)
{
    test_estimate();

    assert(argc == 3);
    snprintf(dir, sizeof(dir), "%s", argv[1]);
    char command[1200];
    snprintf(command, sizeof(command), "cp %s %s/ls.abc123.so", argv[2], dir);
    assert(system(command) == 0);

    // No `active` file: OAI's own estimator, reported as "default".
    chest_init(dir);
    assert(chest_get() == NULL);
    assert(status_has("\"active\": \"default\""));

    // Naming a library in `active` loads it.
    write_active("ls.abc123.so");
    assert(status_has("\"active\": \"ls\""));
    chest_fn_t estimator = chest_get();
    assert(estimator != NULL);
    const float z[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    float h[24];
    estimator(z, h, 1);
    assert(h[0] == 1 && h[1] == 2 && h[2] == 2 && h[3] == 3 && h[22] == 11 && h[23] == 12);

    // Call times show up as count and percentiles.
    for (int i = 1; i <= 100; i++)
        chest_record(i * 1000);  // 1 to 100 us
    assert(status_has("\"calls\": 100"));
    assert(status_has("\"p50_us\": 51.0") && status_has("\"p99_us\": 100.0"));

    // A library that cannot be loaded: keep the current one and say why.
    write_active("missing.000000.so");
    assert(status_has("\"error\": \"cannot load missing.000000.so"));
    assert(chest_get() == estimator);
    assert(status_has("\"active\": \"ls\""));

    // An empty `active` goes back to OAI's estimator and clears the error.
    write_active("");
    assert(status_has("\"active\": \"default\""));
    assert(chest_get() == NULL);
    assert(status_has("\"error\": \"\""));

    printf("ok\n");
    return 0;
}
