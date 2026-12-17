/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#ifndef CHEST_PLUGIN_H
#define CHEST_PLUGIN_H

#include <stdint.h>

// The contract. A candidate estimator is one C function with this signature,
// called once per RX antenna and DMRS symbol:
//
//   z: LS estimates on the DMRS pilots, 6 * n_prb complex values (re, im, re, im, ...).
//      Pilot m sits on subcarrier k = 2m and holds y * conj(x): channel plus noise.
//   h: channel on all 12 * n_prb subcarriers, same layout and scale as z.
//
// Rules: no state between calls, no heap, no I/O, libm only.
typedef void (*chest_fn_t)(const float *z, float *h, int n_prb);
#define CHEST_SYMBOL "channel_estimator"

// --- The plugin library (libchest_hotswap.so) ---------------------------------

// Starts the thread that follows <hotswap_dir>/active and writes
// <hotswap_dir>/status.json. Until the folder exists, OAI's estimator is used.
int chest_init(const char *hotswap_dir);

// The estimator to use right now; NULL means OAI's built-in one.
chest_fn_t chest_get(void);

// Reports how long one call of the estimator took.
void chest_record(uint64_t ns);

// Runs `fn` on the gNB's fixed-point buffers (int16 re/im pairs) for one RX
// antenna and DMRS symbol: LS on every pilot, the estimator, back to int16.
//   pilot       conjugated DMRS symbols, 6 * n_prb of them
//   rx          received OFDM symbol in the frequency domain, fft_size subcarriers
//   k0          first subcarrier of the allocation (it may wrap around fft_size)
//   h           output: channel on the 12 * n_prb subcarriers of the allocation
//   max_ch      output: largest component of h
//   noise_amp2, nest_count
//               noise power and sample count are added to these, as OAI does
void chest_estimate(chest_fn_t fn, const int16_t *pilot, const int16_t *rx, int k0, int fft_size, int n_prb, int16_t *h, int *max_ch,
                    uint64_t *noise_amp2, int *nest_count);

// --- The gNB's access to it ----------------------------------------------------

// The functions above, as loaded from the library. All NULL (OAI's own
// estimator, no overhead) unless the gNB runs with
// --loader.chest.shlibversion _hotswap.
typedef struct {
    typeof(chest_get) *get;
    typeof(chest_record) *record;
    typeof(chest_estimate) *estimate;
} chest_interface_t;

extern chest_interface_t chest_interface;

// Loads the library, starts it and fills the interface.
void load_chest_lib(chest_interface_t *interface);

#endif
