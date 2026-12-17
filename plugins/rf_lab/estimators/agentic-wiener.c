/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Agent-optimized estimator: Wiener smoothing with statistics measured from
// the pilots themselves.
//
// Found by a coding agent that iterated on this testbed: propose, check
// offline, hot-swap, evaluate over the air. Same contract as ls.c:
//
//   z      LS estimates on the 6 * n_prb DMRS pilots, (re, im) pairs
//   h      channel on all 12 * n_prb subcarriers, (re, im) pairs
//
// The idea: a wideband allocation has hundreds of pilots, enough to measure
// how the channel is correlated over frequency in this very slot. No channel
// model and no tuning tables are needed.
//
//   1. The phase between neighboring pilots is a delay (a linear phase ramp
//      over frequency). Measure it and
//   2. remove the ramp, so the channel varies as slowly as possible.
//   3. Measure the correlation c[k] between pilots that are k apart.
//   4. The noise only shows up at k = 0: c[0] is larger than a smooth curve
//      through c[1] and c[2] would predict. The excess is the noise power.
//   5. The Wiener filter for "signal plus white noise" with pilot covariance
//      R and noise power sigma2 is  I - sigma2 * inverse(R).  Apply it to a
//      window of 2 * HALF_WINDOW + 1 pilots around each pilot.
//   6. Interpolate linearly between the smoothed pilots, put the ramp back.

#include <math.h>

#define HALF_WINDOW 4
#define WINDOW (2 * HALF_WINDOW + 1)
#define MAX_PILOTS (6 * 273)
#define RIDGE 3e-4  // regularization of the covariance, relative to the pilot power

void channel_estimator(const float *z, float *h, int n_prb)
{
    if (n_prb < 1 || n_prb > 273)
        return;
    const int n = 6 * n_prb;

    // Few pilots give a poor correlation estimate: use a shorter window.
    int half = (n / 4 - 1) / 2;
    half = half < 1 ? 1 : (half > HALF_WINDOW ? HALF_WINDOW : half);
    const int window = 2 * half + 1;

    // 1. The delay: the phase between neighboring pilots, z[m + 1] * conj(z[m]),
    //    is `slope` radians per pilot, i.e. half of it per subcarrier.
    double lag1_re = 0, lag1_im = 0;
    for (int m = 0; m + 1 < n; m++) {
        lag1_re += z[2 * m + 2] * z[2 * m] + z[2 * m + 3] * z[2 * m + 1];
        lag1_im += z[2 * m + 3] * z[2 * m] - z[2 * m + 2] * z[2 * m + 1];
    }
    const double slope = atan2(lag1_im, lag1_re);

    // 2. Remove the ramp: d[m] = z[m] * conj(ramp[m]) with ramp[m] = exp(j * slope * m).
    //    The ramp is built step by step, so no sin / cos is needed per pilot.
    float ramp_re[MAX_PILOTS], ramp_im[MAX_PILOTS], d_re[MAX_PILOTS], d_im[MAX_PILOTS];
    const double step_re = cos(slope), step_im = sin(slope);
    double re = 1, im = 0;
    for (int m = 0; m < n; m++) {
        ramp_re[m] = re;
        ramp_im[m] = im;
        const double next = re * step_re - im * step_im;
        im = re * step_im + im * step_re;
        re = next;
    }
    for (int m = 0; m < n; m++) {
        d_re[m] = z[2 * m] * ramp_re[m] + z[2 * m + 1] * ramp_im[m];
        d_im[m] = z[2 * m + 1] * ramp_re[m] - z[2 * m] * ramp_im[m];
    }

    // 3. Correlation c[k] between pilots that are k apart. Without the ramp it
    //    is real up to noise, so the real part is all we need.
    double c[WINDOW];
    for (int k = 0; k < window; k++) {
        float sum = 0;
        for (int m = 0; m + k < n; m++)
            sum += d_re[m + k] * d_re[m] + d_im[m + k] * d_im[m];
        c[k] = sum / n;
    }
    if (!(c[0] > 0)) {  // silence
        for (int i = 0; i < 4 * n; i++)
            h[i] = 0;
        return;
    }

    // 4. Noise power: c[0] minus the signal power, which is extrapolated to
    //    k = 0 with a parabola through k = 1 and k = 2. (The sums above divide
    //    by n, not by n - k: that keeps R positive definite. Undo it here.)
    const double u1 = c[1] * n / (n - 1), u2 = c[2] * n / (n - 2);
    double sigma2 = c[0] - (u1 + (u1 - u2) / 3);

    // 5. R[i][j] = c[|i - j|]; invert it by Gauss-Jordan elimination. The
    //    Wiener filter is then I - sigma2 * inverse(R).
    double a[WINDOW][2 * WINDOW];
    for (int i = 0; i < window; i++)
        for (int j = 0; j < window; j++) {
            a[i][j] = c[i > j ? i - j : j - i] + (i == j ? RIDGE * c[0] : 0);
            a[i][window + j] = (i == j);
        }
    for (int i = 0; i < window; i++) {
        const double pivot = 1 / a[i][i];
        for (int j = 0; j < 2 * window; j++)
            a[i][j] *= pivot;
        for (int k = 0; k < window; k++) {
            const double factor = a[k][i];
            if (k != i && factor != 0)
                for (int j = 0; j < 2 * window; j++)
                    a[k][j] -= factor * a[i][j];
        }
    }

    //    Never remove more than the pilot's own weight allows: this keeps the
    //    filter sane when the noise estimate is off.
    double largest = 0;
    for (int i = 0; i < window; i++)
        largest = fmax(largest, a[i][window + i]);
    sigma2 = fmin(fmax(sigma2, 0), 0.95 / largest);

    //    weights[p][j]: weight of the j-th pilot of the window for the pilot
    //    at position p of the window (the middle one, except near the edges).
    float weights[WINDOW][WINDOW];
    for (int p = 0; p < window; p++)
        for (int j = 0; j < window; j++)
            weights[p][j] = (p == j) - sigma2 * a[j][window + p];

    float s_re[MAX_PILOTS + 1], s_im[MAX_PILOTS + 1];  // smoothed pilots
    for (int m = 0; m < n; m++) {
        int start = m - half;
        start = start < 0 ? 0 : (start > n - window ? n - window : start);
        const float *w = weights[m - start];
        float sum_re = 0, sum_im = 0;
        for (int j = 0; j < window; j++) {
            sum_re += w[j] * d_re[start + j];
            sum_im += w[j] * d_im[start + j];
        }
        s_re[m] = sum_re;
        s_im[m] = sum_im;
    }
    s_re[n] = 2 * s_re[n - 1] - s_re[n - 2];  // one more pilot on the line through the last two,
    s_im[n] = 2 * s_im[n - 1] - s_im[n - 2];  // for the last subcarrier

    // 6. Even subcarriers are the smoothed pilots, odd ones the mean of their
    //    neighbors. Put the ramp back; an odd subcarrier is half a step further.
    const float half_re = cos(slope / 2), half_im = sin(slope / 2);
    for (int m = 0; m < n; m++) {
        const float odd_re = 0.5f * (s_re[m] + s_re[m + 1]), odd_im = 0.5f * (s_im[m] + s_im[m + 1]);
        const float odd_ramp_re = ramp_re[m] * half_re - ramp_im[m] * half_im;
        const float odd_ramp_im = ramp_re[m] * half_im + ramp_im[m] * half_re;
        h[4 * m] = s_re[m] * ramp_re[m] - s_im[m] * ramp_im[m];
        h[4 * m + 1] = s_re[m] * ramp_im[m] + s_im[m] * ramp_re[m];
        h[4 * m + 2] = odd_re * odd_ramp_re - odd_im * odd_ramp_im;
        h[4 * m + 3] = odd_re * odd_ramp_im + odd_im * odd_ramp_re;
    }
}
