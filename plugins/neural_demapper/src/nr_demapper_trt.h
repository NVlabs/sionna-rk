/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#ifndef __NR_DEMAPPER_TRT_H__
#define __NR_DEMAPPER_TRT_H__

#include <stdint.h>
#include "nr_demapper_defs.h"

// The function names must match the names in the plugin load (nr_demapper_load.c), the types are in nr_demapper_defs.h

// Plugin API functions

demapper_initfunc_t demapper_init;

demapper_initfunc_t demapper_init_thread;

demapper_shutdownfunc_t demapper_shutdown;

demapper_compute_llrfunc_t demapper_compute_llr;

// Internal functions

int demapper_qam16( c16_t *rxdataF_comp,
                    c16_t *ul_ch_mag,
                    int16_t *ulsch_llr,
                    uint32_t nb_re,
                    uint8_t symbol );

#endif // __NR_DEMAPPER_TRT_H__
