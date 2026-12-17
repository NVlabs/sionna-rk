/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Broken on purpose: the tests check that the offline checks reject it.
// Never returns.
void channel_estimator(const float *z, float *h, int n_prb)
{
    volatile int stop = 0;
    while (!stop)
        h[0] = z[0];
}
