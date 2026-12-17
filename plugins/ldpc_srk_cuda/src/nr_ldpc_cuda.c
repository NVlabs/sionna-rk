/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#define _GNU_SOURCE
#include "PHY/defs_common.h"
#include "PHY/CODING/coding_extern.h"
#include "PHY/CODING/coding_defs.h"
#include "PHY/CODING/nrLDPC_coding/nrLDPC_coding_interface.h"
#include "PHY/CODING/nrLDPC_extern.h"
#include "PHY/CODING/nrLDPC_decoder/nrLDPC_types.h"
#include "PHY/CODING/nrLDPC_decoder/nrLDPCdecoder_defs.h"
#include "common/utils/load_module_shlib.h"
#include "assertions.h"
#include <cuda_runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <unistd.h>
#include <time.h>
#ifdef __aarch64__
#define USE_128BIT
#endif

#define TIMESTAMP_CLOCK_SOURCE CLOCK_MONOTONIC
// interval of the decoding time log
#define STATS_INTERVAL_NS 1280000000ull

struct ThreadContext;
struct ThreadContext* ldpc_decoder_init(int make_stream);
void ldpc_decoder_shutdown();

uint32_t ldpc_decode(struct ThreadContext* context_, cudaStream_t stream, uint32_t BG, uint32_t Z,
                     int8_t const* llr_in, uint32_t block_length,
                     int8_t* llr_bits, uint32_t num_iter,
                     uint32_t perform_syndrome_check);
uint32_t ldpc_decode_batch(struct ThreadContext* context_, cudaStream_t stream, uint32_t BG, uint32_t Z, uint32_t num_cw,
                           int8_t const* llr_in, size_t llr_in_stride, uint32_t block_length,
                           uint8_t* llr_bits, size_t llr_bits_stride, uint32_t num_iter,
                           uint8_t* syndrome_failed, uint32_t early_stop);

// Plugin Init / Shutdown

static __thread struct ThreadContext* context;
static __thread unsigned context_generation;
static unsigned runtime_generation;

// A shutdown invalidates the contexts of all threads: each thread creates a new
// one on its next call. The runtime serializes concurrent initializations.
static bool context_is_stale(void)
{
    return !context || context_generation != __atomic_load_n(&runtime_generation, __ATOMIC_ACQUIRE);
}

static struct ThreadContext* thread_context(void)
{
    unsigned generation = __atomic_load_n(&runtime_generation, __ATOMIC_ACQUIRE);
    if (!context || context_generation != generation) {
        context = ldpc_decoder_init(1);
        context_generation = generation;
    }
    return context;
}

// decoding time per segment, averaged per thread
struct TimeMeasurements {
    unsigned long long avg_ns;
    unsigned long long max_ns;
    size_t count;
};
static __thread struct TimeMeasurements decode_time = {};
static unsigned long long last_stats_ns;

static void add_measurement(struct TimeMeasurements* time, unsigned long long time_ns, size_t max_samples) {
    if (++time->count > max_samples)
        time->count = max_samples;
    time->avg_ns = (unsigned long long)((long long)time->avg_ns + ((long long)time_ns - (long long)time->avg_ns) / (long long)time->count);
    if (time_ns > time->max_ns)
        time->max_ns = time_ns;
}

static unsigned long long timestamp_ns(void) {
    struct timespec ts;
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts );
    return ts.tv_nsec + 1000000000ull * ts.tv_sec;
}

// logs the average decoding time of the calling thread every STATS_INTERVAL_NS
static void log_decode_time(unsigned long long now_ns) {
    unsigned long long prev_ns = __atomic_load_n(&last_stats_ns, __ATOMIC_ACQUIRE);
    if (now_ns - prev_ns > STATS_INTERVAL_NS
     && __atomic_compare_exchange_n(&last_stats_ns, &prev_ns, now_ns, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      LOG_I(NR_PHY, "SRK CUDA LDPC decoder: %9.2f us / seg (max %9.2f us)\n", decode_time.avg_ns / 1000.0, decode_time.max_ns / 1000.0);
    }
}

int32_t LDPCinit( void )
{
    if (!thread_context())
        return -1;
    printf("Initialized SRK CUDA LDPC decoder\n");
    fflush(stdout);
    return 0;
}

int32_t LDPCthreadinit( void ) {
    if (context_is_stale()) { // only run initialization for new threads and after a shutdown
        printf("Initialized new SRK CUDA LDPC decoder context\n");
        fflush(stdout);
    }
    if (!thread_context())
        return -1;
    return 0;
}

int32_t LDPCshutdown( void )
{
    printf("Shutting down SRK CUDA LDPC decoder\n");
    fflush(stdout);
    ldpc_decoder_shutdown();
    context_generation = __atomic_add_fetch(&runtime_generation, 1, __ATOMIC_RELEASE);
    context = NULL;
    return 0;
}

int32_t LDPCdecoder(t_nrLDPC_dec_params *p_decParams,
                    int8_t *p_llr,
                    uint8_t *p_out,
                    t_nrLDPC_time_stats *time_stats,
                    decode_abort_t *ab) {
    // in case no explicit pre-initialization was performed for this thread
    struct ThreadContext* ctx = thread_context();

    unsigned long long begin_ns = timestamp_ns();
    uint32_t num_iter = ldpc_decode(ctx, 0, p_decParams->BG, p_decParams->Z,
                                    p_llr, p_decParams->Kprime,
                                    (int8_t*)p_out, p_decParams->numMaxIter,
                                    !p_decParams->check_crc); // additional syndrome check required?
    unsigned long long end_ns = timestamp_ns();
    add_measurement(&decode_time, end_ns - begin_ns, 500);

    log_decode_time(end_ns);

    // verify reconstructed output using custom CRC check, if given
    if (p_decParams->check_crc && num_iter < p_decParams->numMaxIter // note: now index of successful iteration
     && !p_decParams->check_crc((uint8_t*)p_out, p_decParams->Kprime, p_decParams->crc_type)) {
      LOG_D(PHY, "set abort: CRC after %d\n", num_iter);
      set_abort(ab, true);
      return p_decParams->numMaxIter+1;
    }
    // otherwise communicate failed reconstructions detected using syndrome
    else if (!p_decParams->check_crc && num_iter >= p_decParams->numMaxIter) {
      LOG_D(PHY, "set abort: syndrome after %d\n", num_iter);
      set_abort(ab, true);
      return p_decParams->numMaxIter+1;
    }

    return num_iter;
}

#ifdef LDPC_BATCH_DECODER
// Decodes all `num` segments of a transport block with one call to the GPU.
// Called by OAI's nrLDPC_coding_decoder (compiled into this library with
// LDPC_BATCH_DECODER) after the thread pool has prepared the LLRs.
int32_t LDPCdecoder_batch(t_nrLDPC_dec_params *p_decParams,
                          uint32_t num,
                          int8_t *llr,
                          size_t llr_stride,
                          int8_t *out,
                          size_t out_stride,
                          bool *success,
                          decode_abort_t *ab) {
    struct ThreadContext* ctx = thread_context();

    // without a CRC check, the syndrome tells which segments failed
    uint8_t syndrome_failed[num];
    unsigned long long begin_ns = timestamp_ns();
    uint32_t num_iter = ldpc_decode_batch(ctx, 0, p_decParams->BG, p_decParams->Z, num,
                                          llr, llr_stride, p_decParams->Kprime,
                                          (uint8_t*)out, out_stride, p_decParams->numMaxIter,
                                          p_decParams->check_crc ? NULL : syndrome_failed, 1);
    unsigned long long end_ns = timestamp_ns();
    add_measurement(&decode_time, (end_ns - begin_ns) / num, 500);
    log_decode_time(end_ns);

    bool all = true;
    for (uint32_t i = 0; i < num; i++) {
      success[i] = num_iter < p_decParams->numMaxIter
                && (p_decParams->check_crc
                    ? p_decParams->check_crc((uint8_t*)out + i * out_stride, p_decParams->Kprime, p_decParams->crc_type)
                    : !syndrome_failed[i]);
      all &= success[i];
    }
    if (!all) {
      LOG_D(PHY, "set abort: a segment of the batch failed\n");
      set_abort(ab, true);
    }
    return 0;
}
#endif

// slot coding interface, nrLDPC_coding_init/decoder/encoder/shutdown come from OAI's segment coding

int32_t nrLDPC_coding_threadinit(void)
{
#ifdef LDPC_BATCH_DECODER
  // The worker threads only prepare the LLRs. The thread that calls
  // nrLDPC_coding_decoder runs the GPU decoder and creates its context on first use.
  return 0;
#else
  return LDPCthreadinit();
#endif
}
