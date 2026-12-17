/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#include <cuda_runtime.h>
#include <vector>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <time.h>
#include <assert.h>
#include <stdint.h>
#include <mutex>

#include "ldpc_tables_bg1.h"
#include "ldpc_tables_bg2.h"

#define TIMESTAMP_CLOCK_SOURCE CLOCK_MONOTONIC

// START marker-grid-blocks-util
inline __host__ __device__ uint32_t blocks_for(uint32_t elements, int block_size) {
    return int( uint32_t(elements + (block_size-1)) / uint32_t(block_size) );
}
// END marker-grid-blocks-util

#define USE_UNIFIED_MEMORY
//#define ENABLE_DGX_OPTIMIZATIONS
//#define PRINT_TIMES

#ifdef USE_UNIFIED_MEMORY

#ifndef ENABLE_DGX_OPTIMIZATIONS
#define cudaMallocStaging(pp, size, hostFlags) cudaHostAlloc(pp, size, hostFlags)
#define cudaFreeStaging cudaFreeHost
#else
#define cudaMallocStaging(pp, size, hostFlags) cudaMallocManaged(pp, size)
#define cudaFreeStaging cudaFree
#endif

#else

#define cudaMallocStaging(pp, size, hostFlags) cudaMalloc(pp, size)
#define cudaFreeStaging cudaFree

#endif

static uint32_t const* bg_cn_degree[2][8] = {};
static uint32_t const* bg_vn_degree[2][8] = {};
static uint32_t const* bg_cn[2][8] = {};
static uint32_t const* bg_vn[2][8] = {};
static uint32_t bg_cn_size[2][8] = {};
static uint32_t bg_vn_size[2][8] = {};

static uint32_t const MAX_BG_ROWS = 46;
static uint32_t const MAX_BG_COLS = 68;
static uint32_t const MAX_Z = 384; // lifting set according to 38.212 Tab 5.3.2-1
static uint32_t const MAX_BLOCK_LENGTH = MAX_BG_COLS * MAX_Z;

// START marker-batch-slots
// Batch decoding: up to MAX_BATCH codewords with the same base graph and
// lifting factor are decoded by one set of kernel launches. Every codeword of
// the batch owns one fixed-size slot in each buffer.
static uint32_t const MAX_BATCH = 32;
static uint32_t const CW_SLOT = MAX_BG_COLS * MAX_Z;                 // LLRs of one codeword
static uint32_t const MSG_SLOT = MAX_BG_ROWS * MAX_BG_COLS * MAX_Z;  // CN-to-VN messages of one codeword
static uint32_t const BITS_SLOT = (MAX_BLOCK_LENGTH + 7) / 8;        // packed output bits of one codeword
static uint32_t const SYNDROME_SLOT = (MAX_BG_ROWS * MAX_Z + 31) / 32;
// END marker-batch-slots

// START marker-dtypes
static const int MAX_LLR_ACCUMULATOR_VALUE = 127;
typedef int8_t llr_accumulator_t;
static const int MAX_LLR_MSG_VALUE = 127;
typedef int8_t llr_msg_t;
// END marker-dtypes

// START marker-normalization-factor
#define APPLY_NORMALIZATION_INT(x) (x*3/4)
// END marker-normalization-factor

// START marker-thread-context
struct ThreadContext {
    cudaStream_t stream = 0;

    // Device memory declarations - use raw pointers instead of device symbols
    int8_t* llr_in_buffer = nullptr;
    uint8_t* llr_bits_out_buffer = nullptr;
    uint32_t* syndrome_buffer = nullptr;
#ifndef USE_UNIFIED_MEMORY
    uint32_t* host_syndrome_buffer = nullptr;
#endif
    llr_msg_t* llr_msg_buffer = nullptr;
    llr_accumulator_t* llr_total_buffer = nullptr;
    uint32_t* unsat_buffer = nullptr; // early stop flags of two iterations

    // list of thread contexts for shutdown
    ThreadContext* next_initialized_context = nullptr;
};
static __thread ThreadContext thread_context = { };
// END marker-thread-context

static ThreadContext* initialized_thread_contexts = nullptr;
static std::mutex runtime_mutex;

#ifdef PRINT_TIMES
struct TimeMeasurements {
    unsigned long long avg_ns;
    unsigned long long max_ns;
    size_t count;
};
static __thread struct TimeMeasurements input_copy_time = {};
static __thread struct TimeMeasurements output_copy_time = {};
static __thread struct TimeMeasurements decoding_time = {};

static unsigned add_measurement(struct TimeMeasurements* time, unsigned long long time_ns, size_t max_samples) {
    size_t samples = ++time->count;
    if (samples > max_samples)
        samples = max_samples;
    time->avg_ns = (unsigned long long)((long long)time->avg_ns + (long long)(time_ns - time->avg_ns) / (int) samples);
    if (time_ns > time->max_ns)
        time->max_ns = time_ns;
    return time->count;
}
#endif

static bool cuda_succeeded(cudaError_t err, const char* file, int line) {
    if (err == cudaSuccess)
        return true;
    printf("CUDA error %d: %s; in %s|%d|\n", (int) err, cudaGetErrorString(err), file, line);
    return false;
}

#define CUDA_SUCCEEDED(call) cuda_succeeded((call), __FILE__, __LINE__)
#define CHECK_CUDA(call) ((void) CUDA_SUCCEEDED(call))

ThreadContext& ldpc_decoder_init_context(int make_stream);

struct BaseGraph {
    uint32_t num_rows;
    uint32_t num_cols;
    uint32_t num_edges;
    uint32_t const* cn_degree;
    uint32_t const* vn_degree;
    uint32_t const* cn;
    uint32_t const* vn;
    uint32_t cn_stride;
    uint32_t vn_stride;
};

static int lifting_set_index(uint32_t Z) {
    static uint32_t const s_val[8][8] = {{2, 4, 8, 16, 32, 64, 128, 256},
             {3, 6, 12, 24, 48, 96, 192, 384},
             {5, 10, 20, 40, 80, 160, 320},
             {7, 14, 28, 56, 112, 224},
             {9, 18, 36, 72, 144, 288},
             {11, 22, 44, 88, 176, 352},
             {13, 26, 52, 104, 208},
             {15, 30, 60, 120, 240}};

    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            if (Z == s_val[i][j])
                return i;
    return -1;
}

static BaseGraph get_basegraph(uint32_t BG, uint32_t Z) {
    BaseGraph bg;
    uint32_t num_nnz;
    // select base graph dimensions
    if (BG == 1) {
        bg.num_rows = 46;
        bg.num_cols = 68;
        num_nnz = 316; // num non-zero elements in BG
    }
    else {
        bg.num_rows = 42;
        bg.num_cols = 52;
        num_nnz = 197; // num non-zero elements in BG
    }

    // number of variable nodes
    // uint32_t num_vns = bg.num_cols * Z;
    // number of check nodes
    // uint32_t num_cns = bg.num_rows * Z;

    // number of edges/messages in the graph
    bg.num_edges = num_nnz * Z;

    // lifting set according to 38.212 Tab 5.3.2-1
    int ils = lifting_set_index(Z);
    assert(ils != -1 && "Lifting factor not found in lifting set");

    bg.cn_degree = bg_cn_degree[BG-1][ils];
    bg.vn_degree = bg_vn_degree[BG-1][ils];
    bg.cn = bg_cn[BG-1][ils];
    bg.vn = bg_vn[BG-1][ils];
    bg.cn_stride = bg_cn_size[BG-1][ils] / (sizeof(bg.cn[0]) * bg.num_rows);
    bg.vn_stride = bg_vn_size[BG-1][ils] / (sizeof(bg.vn[0]) * bg.num_cols);

    return bg;
 }

// threads per block of the node kernels; every thread updates one node
#define NODE_KERNEL_BLOCK 512

// START marker-early-stop-flags
// Early stop: in every iteration, each block of the CN kernel reports whether one
// of its check nodes is not satisfied. A codeword without such a report is
// decoded, and all later kernel launches return immediately for it.
// The flags of two consecutive iterations are kept apart: [iteration & 1][codeword][block].
static uint32_t const MAX_CN_BLOCKS = (MAX_BG_ROWS * MAX_Z + NODE_KERNEL_BLOCK - 1) / NODE_KERNEL_BLOCK;
static uint32_t const UNSAT_FLAGS = MAX_BATCH * MAX_CN_BLOCKS;

// True if one of the `num_flags` flags is set. The first two warps of the block
// read one flag per thread, which is faster than a loop in a single thread.
// All threads of the block must call this function.
__device__ inline bool any_flag_set(uint32_t const* flags, uint32_t num_flags) {
    static_assert(MAX_CN_BLOCKS <= 64, "two warps read the flags");
    __shared__ uint32_t warp_any[2];
    uint32_t flag = threadIdx.x < num_flags ? flags[threadIdx.x] : 0;
    flag = __any_sync(0xffffffff, flag);
    if (threadIdx.x == 0 || threadIdx.x == 32)
        warp_any[threadIdx.x / 32] = flag;
    __syncthreads();
    return warp_any[0] | warp_any[1];
}
// END marker-early-stop-flags

// START marker-cnp-kernel
__launch_bounds__(NODE_KERNEL_BLOCK, 3)
static __global__ void update_cn_kernel(llr_accumulator_t const* __restrict__ llr_total, llr_msg_t* __restrict__ llr_msg,
                                        uint32_t Z, uint32_t const* __restrict__ bg_cn, uint32_t const* __restrict__ bg_cn_degree, uint32_t max_degree, uint32_t num_rows,
                                        bool first_iter,
                                        uint32_t const* __restrict__ unsat_prev, uint32_t* __restrict__ unsat_next) {
    // batch: blockIdx.y selects the codeword; offset the (local) buffer pointers
    // to the start of its slot, so that all indexing below is per codeword
    llr_total += blockIdx.y * CW_SLOT;
    llr_msg += blockIdx.y * MSG_SLOT;

    // early stop: nothing to do if all check nodes of this codeword were satisfied before
    __shared__ uint32_t block_unsat;
    if (unsat_next) {
        unsat_prev += blockIdx.y * MAX_CN_BLOCKS;
        unsat_next += blockIdx.y * MAX_CN_BLOCKS;
        if (threadIdx.x == 0)
            block_unsat = 0;
        if (!first_iter && !any_flag_set(unsat_prev, gridDim.x)) {
            if (threadIdx.x == 0)
                unsat_next[blockIdx.x] = 0; // stays decoded
            return;
        }
    }
    uint32_t parity = 0; // of the hard decisions of the connected variable nodes

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t i = tid % Z; // for i in range(Z)
    uint32_t idx_row = tid / Z; // for idx_row in range(num_rows)
    uint32_t cn_degree = 0;
    uint32_t const* check_nodes = nullptr;

    // search the "extrinsic" min of all incoming LLRs
    // this means we need to find the min and the second min of all incoming LLRs
    int min_1 = INT_MAX;
    int min_2 = INT_MAX;
    int idx_min = -1;
    int node_sign = 1;
    uint32_t msg_signs = 0; // bitset, 0 == positive; max degree is 19

    if (idx_row < num_rows) {
    cn_degree = bg_cn_degree[idx_row];
    // list of tuples (idx_col = idx_vn, s), laid out row-major
    check_nodes = &bg_cn[idx_row * max_degree];
    for (uint32_t ii = 0; ii < cn_degree; ++ii) {
        uint32_t cn = check_nodes[ii];

        // each entry packs a node index (low 16 bits) and a cyclic shift (high 16 bits)
        uint32_t idx_col = cn & 0xffffu; // note: little endian
        uint32_t s = cn >> 16;           // ...
        uint32_t msg_offset = idx_row + idx_col * num_rows;

        uint32_t msg_idx = msg_offset * Z + i;

        // total VN message
        int t = llr_total[idx_col*Z + (i+s)%Z];
        parity ^= (t < 0);

        // make extrinsic by subtracting the previous msg
        if (!first_iter)
            t -= __ldg(&llr_msg[msg_idx]);

        // store sign for 2nd recursion
        // note: could be also used for syndrome-based check or early termination
        int sign = (t >= 0 ? 1 : -1);
        node_sign *= sign;
        msg_signs |= (t < 0) << ii; // for later sign calculation

        // find min and second min
        int t_abs = abs(t);
        if (t_abs < min_1) {
            min_2 = min_1;
            min_1 = t_abs;
            idx_min = msg_idx;
        } else if (t_abs < min_2)
            min_2 = t_abs;
    }
    }

    // normalized min-sum: scale outgoing CN message magnitudes
    min_1 = APPLY_NORMALIZATION_INT(min_1);
    min_2 = APPLY_NORMALIZATION_INT(min_2);

    // clip msg magnitudes to MAX_LLR_MSG_VALUE
    min_1 = min(max(min_1, -MAX_LLR_MSG_VALUE), MAX_LLR_MSG_VALUE);
    min_2 = min(max(min_2, -MAX_LLR_MSG_VALUE), MAX_LLR_MSG_VALUE);

    // apply min and second min to the outgoing LLR
    if (idx_row < num_rows) {
    for (uint32_t ii = 0; ii < cn_degree; ++ii) {
         uint32_t cn = check_nodes[ii];

        // each entry packs a node index (low 16 bits) and a cyclic shift (high 16 bits)
        uint32_t idx_col = cn & 0xffffu; // note: little endian
        uint32_t msg_offset = idx_row + idx_col * num_rows;

        uint32_t msg_idx = msg_offset * Z + i;
        int min_val;
        if (msg_idx == idx_min)
            min_val = min_2;
        else
            min_val = min_1;

        int msg_sign = (msg_signs >> ii) & 0x1 ? -1 : 1;

        // and update outgoing msg including sign
        llr_msg[msg_idx] = llr_msg_t(min_val * node_sign * msg_sign);
    }
    }

    // early stop: one report per block. The first iteration always reports "not decoded",
    // so that every codeword gets at least one iteration.
    if (unsat_next) {
        if (__any_sync(0xffffffff, parity))
            block_unsat = 1;
        __syncthreads();
        if (threadIdx.x == 0)
            unsat_next[blockIdx.x] = first_iter ? 1 : block_unsat;
    }
}
// END marker-cnp-kernel

// START marker-vnp-kernel
__launch_bounds__(NODE_KERNEL_BLOCK, 3)
static __global__ void update_vn_kernel(llr_msg_t const* __restrict__ llr_msg, int8_t const* __restrict__ llr_ch, llr_accumulator_t* __restrict__ llr_total,
                                        uint32_t Z, uint32_t const* __restrict__ bg_vn, uint32_t const* __restrict__ bg_vn_degree, uint32_t max_degree, uint32_t num_cols, uint32_t num_rows,
                                        uint32_t const* __restrict__ unsat, uint32_t num_cn_blocks) {
    // batch: offset the buffer pointers to this codeword's slot (blockIdx.y)
    llr_msg += blockIdx.y * MSG_SLOT;
    llr_ch += blockIdx.y * CW_SLOT;
    llr_total += blockIdx.y * CW_SLOT;

    // early stop: keep the LLRs of a decoded codeword
    if (unsat && !any_flag_set(unsat + blockIdx.y * MAX_CN_BLOCKS, num_cn_blocks))
        return;

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t i = tid % Z; // for i in range(Z)
    uint32_t idx_col = tid / Z; // for idx_col in range(num_cols)

    int msg_sum = 0;
    // accumulate all incoming LLRs
    if (idx_col < num_cols) {
    uint32_t vn_degree = bg_vn_degree[idx_col];
    // list of tuples (idx_row = index_cn, s), laid out column-major
    uint32_t const* variable_nodes = &bg_vn[idx_col * max_degree];
    for (uint32_t j = 0; j < vn_degree; ++j) {
        uint32_t vn = variable_nodes[j];

        // each entry packs a node index (low 16 bits) and a cyclic shift (high 16 bits)
        uint32_t idx_row = vn & 0xffffu; // note: little endian
        uint32_t s = vn >> 16;           // ...
        if (idx_row >= num_rows)
            continue; // row dropped at this code rate, see used_rows()
        uint32_t msg_offset = idx_row + idx_col * num_rows;

        // index of the msg in the LLR array
        // it is the idx_col-th variable node, and the j-th message from the idx_row-th check node
        uint32_t msg_idx = msg_offset * Z + (i-s+(Z<<8))%Z;

        // accumulate all incoming LLRs
        msg_sum += llr_msg[msg_idx];
    }
    }

    // add the channel LLRs
    if (idx_col < num_cols)
        msg_sum += llr_ch[idx_col*Z + i];

    // clip the sum to the range of the accumulator
    msg_sum = min(max(msg_sum, -MAX_LLR_ACCUMULATOR_VALUE), MAX_LLR_ACCUMULATOR_VALUE);

    if (idx_col < num_cols)
        llr_total[idx_col*Z + i] = llr_accumulator_t(msg_sum);
}
// END marker-vnp-kernel

__launch_bounds__(512, 3)
static __global__ void compute_syndrome_kernel(llr_accumulator_t const* __restrict__ llr_total, uint32_t* __restrict__ syndrome,
                                               uint32_t Z, uint32_t const* __restrict__ bg_cn, uint32_t const* __restrict__ bg_cn_degree, uint32_t max_degree, uint32_t num_rows) {
    // batch: offset the buffer pointers to this codeword's slot (blockIdx.y)
    llr_total += blockIdx.y * CW_SLOT;
    syndrome += blockIdx.y * SYNDROME_SLOT;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t i = tid % Z; // for i in range(Z)
    uint32_t idx_row = tid / Z; // for idx_row in range(num_rows)

    __syncwarp();

    uint32_t sign = 0;
    if (idx_row < num_rows) {
        uint32_t cn_degree = bg_cn_degree[idx_row];
        uint32_t const* check_nodes = &bg_cn[idx_row * max_degree];
        for (uint32_t ii = 0; ii < cn_degree; ++ii) {
            uint32_t cn = check_nodes[ii];

            // each entry packs a node index (low 16 bits) and a cyclic shift (high 16 bits)
            uint32_t idx_col = cn & 0xffffu; // note: little endian
            uint32_t s = cn >> 16;           // ...

            uint32_t t = llr_total[idx_col*Z + (i+s)%Z] < 0;
            sign = sign ^ t;
        }
    }

    sign = __any_sync(0xffffffff, sign);
    if (threadIdx.x % 32 == 0 && idx_row < num_rows)
        syndrome[tid / 32] = sign;
}

static const uint32_t PACK_BITS_KERNEL_THREADS = 256;

// START marker-pack-bits
__launch_bounds__(PACK_BITS_KERNEL_THREADS, 6)
static __global__ void pack_bits_kernel(llr_accumulator_t const* __restrict__ llr_total, uint8_t* __restrict__ bits, uint32_t block_length) {
    // batch: offset the buffer pointers to this codeword's slot (blockIdx.y)
    llr_total += blockIdx.y * CW_SLOT;
    bits += blockIdx.y * BITS_SLOT;

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    uint32_t coop_byte = 0;
    // 1 bit per thread
    if (tid < block_length)
        coop_byte = (llr_total[tid] < 0) << (7 - (threadIdx.x & 7)); // note: highest to lowest bit

    // use fast lane shuffles to assemble one byte per group of 8 adjacent threads
    coop_byte += __shfl_xor_sync(0xffffffff, coop_byte, 1); // xxyyzzww
    coop_byte += __shfl_xor_sync(0xffffffff, coop_byte, 2); // xxxxyyyy
    coop_byte += __shfl_xor_sync(0xffffffff, coop_byte, 4); // xxxxxxxx

    // share bytes across thread group to allow one coalesced write by first N threads
    __shared__ uint32_t bit_block_shared[PACK_BITS_KERNEL_THREADS / 8];
    if ((threadIdx.x & 0x7) == 0)
        bit_block_shared[threadIdx.x / 8] = coop_byte;

    __syncthreads();

    // the first (PACK_BITS_KERNEL_THREADS / 8) threads pack 8 bits each
    if (threadIdx.x < PACK_BITS_KERNEL_THREADS / 8 && blockIdx.x * PACK_BITS_KERNEL_THREADS + threadIdx.x * 8 < block_length) {
        bits[blockIdx.x * PACK_BITS_KERNEL_THREADS / 8 + threadIdx.x] = bit_block_shared[threadIdx.x];
    }
}
// END marker-pack-bits

// START marker-used-rows
// Number of base graph rows that take part in the decoding.
//
// Beyond the first four rows, every row r has its own parity bits: the Z variable
// nodes of column (num_cols - num_rows) + r, which are connected to this row only.
// At a high code rate, most of these parity bits are not transmitted and their
// LLRs are zero. Such a row only sends zero messages and can be dropped together
// with its column, without changing the result.
static uint32_t used_rows(BaseGraph const& bg, uint32_t Z, uint32_t num, int8_t const* llr_in, size_t llr_in_stride) {
    const uint32_t first_parity_col = bg.num_cols - bg.num_rows;
    uint32_t rows = 4;
    for (uint32_t cw = 0; cw < num; ++cw) {
        int8_t const* llr = llr_in + cw * llr_in_stride;
        for (uint32_t r = bg.num_rows; r > rows; --r) {
            int8_t const* parity = llr + (first_parity_col + r - 1) * Z;
            // all Z LLRs are zero if the first one is and each one equals its successor
            const bool transmitted = parity[0] != 0 || memcmp(parity, parity + 1, Z - 1) != 0;
            if (transmitted) {
                rows = r;
                break;
            }
        }
    }
    return rows;
}
// END marker-used-rows
static bool use_full_graph = false; // for tests

// Decodes `num` codewords (num <= MAX_BATCH) of the same base graph and lifting factor.
static uint32_t decode_batch(ThreadContext& context, cudaStream_t stream, BaseGraph bg, uint32_t Z, uint32_t num,
                             int8_t const* llr_in, size_t llr_in_stride, uint32_t block_length,
                             uint8_t* llr_bits, size_t llr_bits_stride, uint32_t num_iter,
                             uint8_t* syndrome_failed, uint32_t early_stop) {
    // decode on the part of the graph that this code rate uses
    if (!use_full_graph) {
        const uint32_t rows = used_rows(bg, Z, num, llr_in, llr_in_stride);
        bg.num_cols -= bg.num_rows - rows;
        bg.num_rows = rows;
    }

    const uint32_t num_llrs = bg.num_cols * Z;
    const uint32_t num_cn = bg.num_rows * Z;
    const uint32_t num_syndrome_words = blocks_for(num_cn, 32);
    const uint32_t num_out_bytes = blocks_for(block_length, 8);
    const bool perform_syndrome_check = syndrome_failed != nullptr;

#ifdef PRINT_TIMES
    struct timespec ts_begin, ts_cursor, ts_end;
    unsigned long long time_ns;
    size_t message_count;

    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_begin );
#endif

    int8_t const *mapped_llr_in = context.llr_in_buffer;
    // START marker-copy-input
    // copy input data to device-visible memory, one slot per codeword
    for (uint32_t cw = 0; cw < num; ++cw) {
        int8_t* slot = const_cast<int8_t*>(mapped_llr_in) + cw * CW_SLOT;
#ifdef USE_UNIFIED_MEMORY
        memcpy(slot, llr_in + cw * llr_in_stride, num_llrs * sizeof(*llr_in));
#else
        CHECK_CUDA(cudaMemcpyAsync(slot, llr_in + cw * llr_in_stride, num_llrs * sizeof(*llr_in), cudaMemcpyHostToDevice, stream));
#endif
    }
    // END marker-copy-input

#ifdef PRINT_TIMES
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_cursor );

    time_ns = ts_cursor.tv_nsec - ts_begin.tv_nsec + 1000000000ll * (ts_cursor.tv_sec - ts_begin.tv_sec);
    message_count = add_measurement(&input_copy_time, time_ns, 500);
    if (message_count % 500 == 0) {
      time_ns = input_copy_time.avg_ns;
      printf("Input copy time: %llu us %llu ns\n", time_ns / 1000, time_ns - time_ns / 1000 * 1000);
      fflush(stdout);
    }
#endif

    int8_t const* llr_total = mapped_llr_in;

    // START marker-batch-launch
    for (uint32_t i = 0; i < num_iter; ++i) {
        dim3 threads(NODE_KERNEL_BLOCK);

        // early stop: this iteration reads the flags of the previous one and writes its own
        uint32_t* unsat_prev = early_stop ? context.unsat_buffer + ((i + 1) & 1) * UNSAT_FLAGS : nullptr;
        uint32_t* unsat_next = early_stop ? context.unsat_buffer + (i & 1) * UNSAT_FLAGS : nullptr;

        // check node update: the second grid dimension is the codeword of the batch
        dim3 blocks_cn(blocks_for(bg.num_rows * Z, threads.x), num);
        // note: llr_msg not not read, only written to in first iteration; will be filled with outputs of this function
        update_cn_kernel<<<blocks_cn, threads, 0, stream>>>(
            llr_total, context.llr_msg_buffer,
            Z, bg.cn, bg.cn_degree, bg.cn_stride, bg.num_rows, i==0,
            unsat_prev, unsat_next);

        // variable node update
        dim3 blocks_vn(blocks_for(bg.num_cols * Z, threads.x), num);
        // note: llr_total only written to
        update_vn_kernel<<<blocks_vn, threads, 0, stream>>>(
            context.llr_msg_buffer, mapped_llr_in, context.llr_total_buffer,
            Z, bg.vn, bg.vn_degree, bg.vn_stride, bg.num_cols, bg.num_rows,
            unsat_next, blocks_cn.x);
        llr_total = context.llr_total_buffer;
    }
    // END marker-batch-launch

    // START marker-pack-output
    uint8_t *mapped_llr_bits_out = context.llr_bits_out_buffer;

    // pack bits
    dim3 threads_pack(PACK_BITS_KERNEL_THREADS);
    dim3 blocks_pack(blocks_for(block_length, threads_pack.x), num);
    pack_bits_kernel<<<blocks_pack, threads_pack, 0, stream>>>(
        llr_total, mapped_llr_bits_out, block_length);
#ifndef USE_UNIFIED_MEMORY
    for (uint32_t cw = 0; cw < num; ++cw)
        CHECK_CUDA(cudaMemcpyAsync(llr_bits + cw * llr_bits_stride, mapped_llr_bits_out + cw * BITS_SLOT, num_out_bytes, cudaMemcpyDeviceToHost, stream));
#endif

    // allow CPU access of output bits while computing syndrome
#ifdef USE_UNIFIED_MEMORY
    if (!CUDA_SUCCEEDED(cudaStreamSynchronize(stream)))
        return num_iter + 1;
#endif
    // END marker-pack-output

#ifdef PRINT_TIMES
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_cursor );
#endif

    // check syndrome if additional testing is requested
    if (perform_syndrome_check) {
        dim3 threads(512);
        dim3 blocks_cn(blocks_for(num_cn, threads.x), num);
        compute_syndrome_kernel<<<blocks_cn, threads, 0, stream>>>(
            context.llr_total_buffer, context.syndrome_buffer,
            Z, bg.cn, bg.cn_degree, bg.cn_stride, bg.num_rows);
#ifndef USE_UNIFIED_MEMORY
      CHECK_CUDA(cudaMemcpyAsync(context.host_syndrome_buffer, context.syndrome_buffer, num * SYNDROME_SLOT * sizeof(*context.syndrome_buffer), cudaMemcpyDeviceToHost, stream));
#endif
    }

    // START marker-copy-output
#ifndef USE_UNIFIED_MEMORY
    // allow CPU access of output bits and syndrome
    if (!CUDA_SUCCEEDED(cudaStreamSynchronize(stream)))
        return num_iter + 1;
#endif

#ifdef USE_UNIFIED_MEMORY
    // note: GPU synchronized before async syndrome check
    for (uint32_t cw = 0; cw < num; ++cw)
        memcpy(llr_bits + cw * llr_bits_stride, mapped_llr_bits_out + cw * BITS_SLOT, num_out_bytes);
#endif
    // END marker-copy-output

#ifdef PRINT_TIMES
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_end );

    time_ns = ts_end.tv_nsec - ts_cursor.tv_nsec + 1000000000ll * (ts_end.tv_sec - ts_cursor.tv_sec);
    message_count = add_measurement(&output_copy_time, time_ns, 500);
    if (message_count % 500 == 0) {
      time_ns = output_copy_time.avg_ns;
      printf("Output copy time: %llu us %llu ns\n", time_ns / 1000, time_ns - time_ns / 1000 * 1000);
      fflush(stdout);
    }
#endif

    if (perform_syndrome_check) {
      uint32_t* p_syndrome;
#ifdef USE_UNIFIED_MEMORY
      // allow reading syndrome
      if (!CUDA_SUCCEEDED(cudaStreamSynchronize(stream)))
          return num_iter + 1;
      p_syndrome = context.syndrome_buffer;
#else
      // note: already synchronized above
      p_syndrome = context.host_syndrome_buffer;
#endif

      // check any errors indicated by syndrome
      for (uint32_t cw = 0; cw < num; ++cw) {
          syndrome_failed[cw] = 0;
          for (uint32_t i = 0; i < num_syndrome_words; i++) {
              if (p_syndrome[cw * SYNDROME_SLOT + i] != 0) {
                  syndrome_failed[cw] = 1;
                  break;
              }
          }
      }
    }

#ifdef PRINT_TIMES
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_end );

    time_ns = ts_end.tv_nsec - ts_begin.tv_nsec + 1000000000ll * (ts_end.tv_sec - ts_begin.tv_sec);
    message_count = add_measurement(&decoding_time, time_ns, 500);
    if (message_count % 500 == 0) {
      time_ns = decoding_time.avg_ns;
      printf("CUDA sync runtime: %llu us %llu ns\n", time_ns / 1000, time_ns - time_ns / 1000 * 1000);
      fflush(stdout);
    }
#endif

    return num_iter-1; // note: now index of successful iteration
}

// Decodes `num_cw` codewords of the same base graph and lifting factor.
//
//   llr_in           input LLRs; codeword i starts at llr_in + i * llr_in_stride
//   llr_bits         packed output bits; codeword i starts at llr_bits + i * llr_bits_stride
//   syndrome_failed  optional, one entry per codeword: set to 1 if its syndrome is not zero
//   early_stop       if not 0, the kernels skip codewords that are already decoded;
//                    this saves time and does not change the decoded bits
//
// Returns num_iter - 1 if the decoder ran, and num_iter + 1 on invalid arguments or CUDA errors.
extern "C" uint32_t ldpc_decode_batch(ThreadContext* context_, cudaStream_t stream, uint32_t BG, uint32_t Z, uint32_t num_cw,
                                      int8_t const* llr_in, size_t llr_in_stride, uint32_t block_length,
                                      uint8_t* llr_bits, size_t llr_bits_stride, uint32_t num_iter,
                                      uint8_t* syndrome_failed, uint32_t early_stop) {
    const uint32_t num_llrs = (BG == 1 ? 68 : BG == 2 ? 52 : 0) * Z;
    if (!llr_in || !llr_bits || num_llrs == 0 || lifting_set_index(Z) < 0 || num_cw == 0 ||
        block_length == 0 || block_length > num_llrs || num_iter == 0)
        return num_iter + 1;

    auto& context = context_ ? *context_ : ldpc_decoder_init_context(0);
    if (context_ && stream == 0)
        stream = context_->stream;

    BaseGraph bg = get_basegraph(BG, Z);

    // larger batches are split
    for (uint32_t first = 0; first < num_cw; first += MAX_BATCH) {
        const uint32_t num = min(MAX_BATCH, num_cw - first);
        uint32_t result = decode_batch(context, stream, bg, Z, num,
                                       llr_in + first * llr_in_stride, llr_in_stride, block_length,
                                       llr_bits + first * llr_bits_stride, llr_bits_stride, num_iter,
                                       syndrome_failed ? syndrome_failed + first : nullptr, early_stop);
        if (result > num_iter)
            return result;
    }
    return num_iter-1;
}

// Decodes one codeword. Returns num_iter + 1 if the optional syndrome check fails.
extern "C" uint32_t ldpc_decode(ThreadContext* context_, cudaStream_t stream, uint32_t BG, uint32_t Z,
                                int8_t const* llr_in, uint32_t block_length,
                                uint8_t* llr_bits, uint32_t num_iter,
                                uint32_t perform_syndrome_check) {
    uint8_t syndrome_failed = 0;
    uint32_t result = ldpc_decode_batch(context_, stream, BG, Z, 1, llr_in, 0, block_length, llr_bits, 0, num_iter,
                                        perform_syndrome_check ? &syndrome_failed : nullptr, 1);
    return syndrome_failed ? num_iter + 1 : result;
}

ThreadContext& ldpc_decoder_init_context(int make_stream) {
    auto& context = thread_context;
    if (context.llr_in_buffer) // lazy
        return context;

    printf("Initializing LDPC context (TID %d)\n", (int) gettid());

    if (make_stream) {
        int highPriority = 0;
        if (cudaDeviceGetStreamPriorityRange(NULL, &highPriority))
            printf("CUDA stream priorities unsupported, %s:%d", __FILE__, __LINE__);
        CHECK_CUDA(cudaStreamCreateWithPriority(&context.stream, cudaStreamNonBlocking, highPriority));

        cudaStreamAttrValue attr = {};
        attr.syncPolicy = cudaSyncPolicyYield;
        cudaStreamSetAttribute(context.stream, cudaStreamAttributeSynchronizationPolicy, &attr);
    }

    // every buffer holds MAX_BATCH codeword slots
    CHECK_CUDA(cudaMallocStaging(&context.llr_in_buffer, MAX_BATCH * CW_SLOT * sizeof(int8_t), cudaHostAllocMapped | cudaHostAllocWriteCombined));
    CHECK_CUDA(cudaMallocStaging(&context.llr_bits_out_buffer, MAX_BATCH * BITS_SLOT * sizeof(uint8_t), cudaHostAllocMapped));
    const uint32_t max_syndrome_words = MAX_BATCH * SYNDROME_SLOT;
    CHECK_CUDA(cudaMallocStaging(&context.syndrome_buffer, max_syndrome_words * sizeof(uint32_t), cudaHostAllocMapped));
#ifndef USE_UNIFIED_MEMORY
    context.host_syndrome_buffer = (uint32_t*) malloc(max_syndrome_words * sizeof(uint32_t));
#endif
    CHECK_CUDA(cudaMalloc(&context.llr_msg_buffer, size_t(MAX_BATCH) * MSG_SLOT * sizeof(llr_msg_t)));
    CHECK_CUDA(cudaMalloc(&context.llr_total_buffer, MAX_BATCH * CW_SLOT * sizeof(llr_accumulator_t)));
    CHECK_CUDA(cudaMalloc(&context.unsat_buffer, 2 * UNSAT_FLAGS * sizeof(uint32_t)));

    // keep track of active thread contexts for shutdown
    ThreadContext* self = &context;
    __atomic_exchange(&initialized_thread_contexts, &self, &self->next_initialized_context, __ATOMIC_ACQ_REL);

    return context;
}

extern "C" ThreadContext* ldpc_decoder_init(int make_stream) {
    std::lock_guard<std::mutex> lock(runtime_mutex);
    if (bg_cn[0][0])  // lazy, global
        return &ldpc_decoder_init_context(make_stream);

    printf("Initializing LDPC runtime %d\n", (int) gettid());

    const uint32_t* table_bg_cn_degree[2][8] = { { BG1_CN_DEGREE_TABLE() }, { BG2_CN_DEGREE_TABLE() } };
    const uint32_t* table_bg_vn_degree[2][8] = { { BG1_VN_DEGREE_TABLE() }, { BG2_VN_DEGREE_TABLE() } };
    const uint32_t table_bg_cn_degree_size[2][8] = { { BG1_CN_DEGREE_TABLE(sizeof) }, { BG2_CN_DEGREE_TABLE(sizeof) } };
    const uint32_t table_bg_vn_degree_size[2][8] = { { BG1_VN_DEGREE_TABLE(sizeof) }, { BG2_VN_DEGREE_TABLE(sizeof) } };
    const void* table_bg_cn[2][8] = { { BG1_CN_TABLE() }, { BG2_CN_TABLE() } };
    const void* table_bg_vn[2][8] = { { BG1_VN_TABLE() }, { BG2_VN_TABLE() } };
    const uint32_t table_bg_cn_size[2][8] = { { BG1_CN_TABLE(sizeof) }, { BG2_CN_TABLE(sizeof) } };
    const uint32_t table_bg_vn_size[2][8] = { { BG1_VN_TABLE(sizeof) }, { BG2_VN_TABLE(sizeof) } };

    for (int b = 0; b < 2; ++b) {
        for (int ils = 0; ils < 8; ++ils) {
            CHECK_CUDA(cudaMalloc(&bg_cn_degree[b][ils], table_bg_cn_degree_size[b][ils]));
            CHECK_CUDA(cudaMemcpy(const_cast<uint32_t*>(bg_cn_degree[b][ils]), table_bg_cn_degree[b][ils], table_bg_cn_degree_size[b][ils], cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMalloc(&bg_vn_degree[b][ils], table_bg_vn_degree_size[b][ils]));
            CHECK_CUDA(cudaMemcpy(const_cast<uint32_t*>(bg_vn_degree[b][ils]), table_bg_vn_degree[b][ils], table_bg_vn_degree_size[b][ils], cudaMemcpyHostToDevice));

            CHECK_CUDA(cudaMalloc(&bg_cn[b][ils], table_bg_cn_size[b][ils]));
            CHECK_CUDA(cudaMemcpy(const_cast<uint32_t*>(bg_cn[b][ils]), table_bg_cn[b][ils], table_bg_cn_size[b][ils], cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMalloc(&bg_vn[b][ils], table_bg_vn_size[b][ils]));
            CHECK_CUDA(cudaMemcpy(const_cast<uint32_t*>(bg_vn[b][ils]), table_bg_vn[b][ils], table_bg_vn_size[b][ils], cudaMemcpyHostToDevice));

            bg_cn_size[b][ils] = table_bg_cn_size[b][ils];
            bg_vn_size[b][ils] = table_bg_vn_size[b][ils];
        }
    }

    return &ldpc_decoder_init_context(make_stream);
}

extern "C" void ldpc_decoder_shutdown() {
    std::lock_guard<std::mutex> lock(runtime_mutex);
    cudaDeviceSynchronize();

    ThreadContext* active_context = nullptr;
    __atomic_exchange(&initialized_thread_contexts, &active_context, &active_context, __ATOMIC_ACQ_REL);
    while (active_context) {
        ThreadContext* next_context = active_context->next_initialized_context;
        cudaFreeStaging(active_context->llr_in_buffer);
        cudaFree(active_context->llr_msg_buffer);
        cudaFreeStaging(active_context->llr_bits_out_buffer);
        cudaFree(active_context->llr_total_buffer);
        cudaFree(active_context->unsat_buffer);
        cudaFreeStaging(active_context->syndrome_buffer);
#ifndef USE_UNIFIED_MEMORY
        free(active_context->host_syndrome_buffer);
#endif
        if (active_context->stream)
            cudaStreamDestroy(active_context->stream);

        *active_context = ThreadContext{};
        active_context = next_context;
    }

    for (int b = 0; b < 2; ++b) {
        for (int ils = 0; ils < 8; ++ils) {
            if (bg_cn_degree[b][ils])
                CHECK_CUDA(cudaFree(const_cast<uint32_t*>(bg_cn_degree[b][ils])));
            if (bg_vn_degree[b][ils])
                CHECK_CUDA(cudaFree(const_cast<uint32_t*>(bg_vn_degree[b][ils])));
            if (bg_cn[b][ils])
                CHECK_CUDA(cudaFree(const_cast<uint32_t*>(bg_cn[b][ils])));
            if (bg_vn[b][ils])
                CHECK_CUDA(cudaFree(const_cast<uint32_t*>(bg_vn[b][ils])));
            bg_cn_degree[b][ils] = nullptr;
            bg_vn_degree[b][ils] = nullptr;
            bg_cn[b][ils] = nullptr;
            bg_vn[b][ils] = nullptr;
            bg_cn_size[b][ils] = 0;
            bg_vn_size[b][ils] = 0;
        }
    }
}

#ifdef ENABLE_NANOBIND

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

NB_MODULE(ldpc_decoder, m) {
    m.def("decode", [](uint32_t BG, uint32_t Z,
                       const nb::ndarray<int8_t, nb::shape<-1>, nb::device::cpu>& llrs,
                       uint32_t block_length, uint32_t num_iter) {
        if (BG != 1 && BG != 2)
            throw nb::value_error("BG must be 1 or 2");
        if (lifting_set_index(Z) < 0)
            throw nb::value_error("Z is not a valid 5G LDPC lifting factor");
        size_t num_llrs = (BG == 1 ? 68 : 52) * Z;
        if (llrs.size() != num_llrs)
            throw nb::value_error("LLR array has an incorrect length");
        if (block_length == 0 || block_length > num_llrs)
            throw nb::value_error("block_length must be between 1 and the number of LLRs");
        if (num_iter == 0)
            throw nb::value_error("num_iter must be greater than zero");
        auto* context = ldpc_decoder_init(1); // lazy

        size_t num_bytes = (block_length + 7) / 8;
        uint8_t *data = new uint8_t[num_bytes];
        memset(data, 0, num_bytes);
        nb::capsule owner(data, [](void *p) noexcept { delete[] (uint8_t*) p; });

        ldpc_decode(context, 0, BG, Z, llrs.data(),
                    block_length, data,
                    num_iter, true);

        return nb::ndarray<nb::numpy, uint8_t>(data, {num_bytes}, owner);
    });
    m.def("decode_batch", [](uint32_t BG, uint32_t Z,
                             const nb::ndarray<int8_t, nb::shape<-1, -1>, nb::c_contig, nb::device::cpu>& llrs,
                             uint32_t block_length, uint32_t num_iter, bool early_stop, bool full_graph) {
        if (BG != 1 && BG != 2)
            throw nb::value_error("BG must be 1 or 2");
        if (lifting_set_index(Z) < 0)
            throw nb::value_error("Z is not a valid 5G LDPC lifting factor");
        size_t num_llrs = (BG == 1 ? 68 : 52) * Z;
        if (llrs.shape(0) == 0 || llrs.shape(1) != num_llrs)
            throw nb::value_error("LLR array must have the shape [batch size, number of LLRs]");
        if (block_length == 0 || block_length > num_llrs)
            throw nb::value_error("block_length must be between 1 and the number of LLRs");
        if (num_iter == 0)
            throw nb::value_error("num_iter must be greater than zero");
        auto* context = ldpc_decoder_init(1); // lazy

        size_t num_cw = llrs.shape(0);
        size_t num_bytes = (block_length + 7) / 8;
        uint8_t *data = new uint8_t[num_cw * num_bytes];
        memset(data, 0, num_cw * num_bytes);
        nb::capsule owner(data, [](void *p) noexcept { delete[] (uint8_t*) p; });

        use_full_graph = full_graph;
        ldpc_decode_batch(context, 0, BG, Z, num_cw, llrs.data(), num_llrs,
                          block_length, data, num_bytes,
                          num_iter, nullptr, early_stop);
        use_full_graph = false;

        return nb::ndarray<nb::numpy, uint8_t>(data, {num_cw, num_bytes}, owner);
    }, nb::arg("BG"), nb::arg("Z"), nb::arg("llrs"), nb::arg("block_length"), nb::arg("num_iter"), nb::arg("early_stop") = true, nb::arg("full_graph") = false);
    m.def("shutdown", &ldpc_decoder_shutdown);
}

#endif
