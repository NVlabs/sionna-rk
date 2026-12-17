/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Broken on purpose: the tests check that the offline checks reject it.
#include <stdlib.h>
// Uses the heap, which the contract forbids.
void channel_estimator(const float *z, float *h, int n_prb)
{
    float *tmp = malloc(sizeof(float) * 24 * n_prb);
    for (int k = 0; k < 24 * n_prb; k++)
        h[k] = tmp[k] = z[k % (12 * n_prb)];
    free(tmp);
}
