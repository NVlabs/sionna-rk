/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Broken on purpose: the tests check that the offline checks reject it.
// Writes one subcarrier past the end of h.
void channel_estimator(const float *z, float *h, int n_prb)
{
    for (int k = 0; k <= 12 * n_prb; k++) {
        h[2 * k] = z[0];
        h[2 * k + 1] = z[1];
    }
}
