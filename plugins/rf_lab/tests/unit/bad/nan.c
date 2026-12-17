/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Broken on purpose: the tests check that the offline checks reject it.
// Returns NaN on every subcarrier.
void channel_estimator(const float *z, float *h, int n_prb)
{
    for (int k = 0; k < 24 * n_prb; k++)
        h[k] = (z[0] - z[0]) / 0.0f;
}
