/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Least-squares channel estimate with linear interpolation.
//
// This is the template: copy it, keep the signature, change the body.
//
// The gNB calls channel_estimator() once per RX antenna and DMRS symbol of
// every PUSCH transmission.
//
//   z      LS estimates on the DMRS pilots: 6 * n_prb complex values, stored
//          as (re, im) pairs. Pilot m sits on subcarrier k = 2m and holds
//          y * conj(x), the received pilot with the known symbol removed,
//          i.e. the channel plus noise.
//   h      Output: the channel on all 12 * n_prb subcarriers (pilots and
//          data), stored as (re, im) pairs at the same scale as z.
//   n_prb  Number of resource blocks of this transmission (1 to 273).
//
// Rules: plain C in a single file, no state between calls, no heap, no I/O,
// only libm. The code is compiled with -Wall -Werror and must pass the output,
// memory and latency checks before it may run in the live gNB.

void channel_estimator(const float *z, float *h, int n_prb)
{
    const int n_pilots = 6 * n_prb;

    for (int m = 0; m < n_pilots; m++) {
        // Even subcarrier k = 2m carries a pilot: keep its LS estimate.
        h[4 * m] = z[2 * m];
        h[4 * m + 1] = z[2 * m + 1];

        // Odd subcarrier k = 2m + 1: the mean of the two neighboring pilots.
        // The last one has no pilot above it and repeats the last pilot.
        const int next = (m + 1 < n_pilots) ? m + 1 : m;
        h[4 * m + 2] = 0.5f * (z[2 * m] + z[2 * next]);
        h[4 * m + 3] = 0.5f * (z[2 * m + 1] + z[2 * next + 1]);
    }
}
