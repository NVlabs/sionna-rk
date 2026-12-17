/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#include "NvInfer.h"
#include "data_processing.h"
#include <cuda_fp16.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <time.h>
#include <assert.h>
#include <alloca.h>
#include <string>

using namespace nvinfer1;

struct Logger : public ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        // suppress info-level messages
        if (severity <= Severity::kWARNING)
            printf("%s\n", msg);
    }
} logger;

std::vector<char> readModelFromFile(char const* filepath) {
    std::vector<char> bytes;
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        logger.log(Logger::Severity::kERROR, filepath);
        return bytes;
    }
    fseek(f, 0, SEEK_END);
    bytes.resize((size_t) ftell(f));
    fseek(f, 0, SEEK_SET);
    if (bytes.size() != fread(bytes.data(), 1, bytes.size(), f))
        logger.log(Logger::Severity::kWARNING, filepath);
    fclose(f);
    return bytes;
}

static IRuntime* runtime = nullptr;
static ICudaEngine* engine = nullptr;

static uint32_t const MAX_BATCH_SIZE = 12; // 273 PRB in blocks of 24 PRB
static uint32_t const MAX_BLOCK_LEN = 288;
static uint32_t const MAX_BITS_PER_SYMBOL = 4;
static uint32_t max_batch_size = 1; // limited by the engine's optimization profile

#define FORCE_HOST_COPY
#ifdef ENABLE_DGX_OPTIMIZATIONS
#define USE_GRAPHS
#endif
// #define PRINT_TIMES

struct GraphWithNodes {
    cudaGraph_t graph = nullptr;
    cudaGraphNode_t input_nodes[4] = { 0 }; // 2x convert and reshape
    cudaKernelNodeParams input_params[4] = { 0 }; // 2x convert and reshape
    cudaGraphNode_t output_nodes[4] = { 0 }; // 2x convert and reshape
    cudaKernelNodeParams output_params[3] = { 0 }; // 2x convert and reshape
};

struct TRTContext {
    cudaStream_t default_stream = 0;
    IExecutionContext* trt = nullptr;
    IExecutionContext* trt_by_batch[MAX_BATCH_SIZE] = { }; // context of the optimization profile serving each batch size
    GraphWithNodes graphs[MAX_BATCH_SIZE]; // one per batch size
    cudaGraphExec_t records[MAX_BATCH_SIZE] = { };
    __half* input_buffer = nullptr;
    __half* input_h_buffer = nullptr;
    __half* batch_buffer = nullptr;
    __half* batch_h_buffer = nullptr;
    __half* output_buffer = nullptr;
    int16_t* decode_buffer = nullptr;

    int16_t* symbol_buffer= nullptr;
    int16_t* h_buffer = nullptr;
    int32_t* aux_buffer = nullptr;
    int16_t* llr_buffer = nullptr;
    //int16_t* ref_buffer = nullptr;
};
static __thread TRTContext thread_context = { };

#ifdef PRINT_TIMES
struct TimeMeasurements {
    unsigned long long total_ns;
    unsigned long long max_ns;
    unsigned count;
};
static __thread struct TimeMeasurements cuda_time;

static unsigned add_measurement(struct TimeMeasurements& time, unsigned long long time_ns) {
    time.total_ns += time_ns;
    if (time_ns > time.max_ns)
        time.max_ns = time_ns;
    return time.count++;
}
#endif

#define CHECK_CUDA(call) do { cudaError_t err = (call); \
    if (err) printf("CUDA error %d: %s; in %s|%d|\n", (int) err, cudaGetErrorString(err), __FILE__, __LINE__); } while (false);

static char const* trt_weight_file = "plugins/neural_receiver/models/nrx_oai.plan";

static size_t max_num_ofdm_symbols = 13;
static size_t max_num_antenna = 1;
static size_t max_num_tx = 1;
static size_t max_num_dmrs_symbols = 3;
static size_t max_num_pilots_per_prb = 6 * max_num_dmrs_symbols;

extern "C" void trt_receiver_configure(char const* weight_file) {
    trt_weight_file = weight_file;
}

TRTContext& trt_receiver_init_context(int make_stream);

void trt_receiver_run(TRTContext* context_, cudaStream_t stream,
                      size_t batch_size, __half const* in_active_ports, size_t num_tx,
                      __half const* in_symbols_real, __half const* in_symbols_imag,
                      size_t num_subcarriers, size_t num_ofdm_symbols, size_t num_antenna,
                      __half const* in_h_real, __half const* in_h_imag, size_t num_pilots,
                      int32_t const* in_dmrs_ofdm_pos, size_t num_dmrs_symbols, // num_tx x num_dmrs_symbols
                      int32_t const* in_dmrs_subcarrier_pos, size_t num_pilots_per_prb,
                      __half* outputs, uint32_t num_bits_per_symbol) {
    auto& context = context_ ? *context_ : trt_receiver_init_context(0);
    if (context_ && stream == 0)
        stream = context_->default_stream;
    // Fail gracefully if the engine/execution context never came up (e.g. the
    // plan failed to deserialize). Without this, the calls below dereference a
    // null execution context and segfault.
    if (!context.trt) {
        fprintf(stderr, "TensorRT: execution context unavailable; skipping receiver inference\n");
        fflush(stderr);
        return;
    }
    auto* trt = context.trt_by_batch[batch_size - 1];
    if (in_symbols_real) {
        Dims4 symbol_dims(batch_size, num_subcarriers, num_ofdm_symbols, num_antenna);
        trt->setTensorAddress("received_real", (void*) in_symbols_real);
        trt->setInputShape("received_real", symbol_dims);
        trt->setTensorAddress("received_imag", (void*) in_symbols_imag);
        trt->setInputShape("received_imag", symbol_dims);

        Dims4 h_dims(batch_size, num_pilots, num_tx, num_antenna);
        trt->setTensorAddress("ls_channel_real", (void*) in_h_real);
        trt->setInputShape("ls_channel_real", h_dims);
        trt->setTensorAddress("ls_channel_imag", (void*) in_h_imag);
        trt->setInputShape("ls_channel_imag", h_dims);

        trt->setTensorAddress("active_users", (void*) in_active_ports);
        trt->setInputShape("active_users", Dims2(batch_size, num_tx));
        trt->setTensorAddress("dmrs_ofdm_indices", (void*) in_dmrs_ofdm_pos);
        trt->setInputShape("dmrs_ofdm_indices", Dims2(num_tx, num_dmrs_symbols));
        trt->setTensorAddress("dmrs_subcarrier_indices", (void*) in_dmrs_subcarrier_pos);
        trt->setInputShape("dmrs_subcarrier_indices", Dims2(num_tx, num_pilots_per_prb / num_dmrs_symbols));
    }
    if (outputs) {
        trt->setTensorAddress("llrs", outputs);
    }
    trt->enqueueV3(stream);
}

#define TIMESTAMP_CLOCK_SOURCE CLOCK_MONOTONIC

static inline void memcpy_0ext(void* target, const void* source, size_t source_size, size_t ext_size) {
    if (source)
        memcpy(target, source, source_size);
    size_t zero_offset = source_size;
    size_t aligned_offset = (zero_offset + 3) / 4 * 4;
    if (aligned_offset != zero_offset && aligned_offset < ext_size) {
        memset((char*) target + zero_offset, 0, aligned_offset - zero_offset);
        zero_offset = aligned_offset;
    }
    memset((char*) target + zero_offset, 0, ext_size - zero_offset);
}

// Decodes batch_size windows of num_batch_subcarriers subcarriers, starting at the given block_offsets, in one inference.
// Windows shorter than MAX_BLOCK_LEN are padded, which requires batch_size == 1.
extern "C" void trt_receiver_decode_block(TRTContext* context_, cudaStream_t stream,
                                          size_t batch_size, size_t const* block_offsets, size_t num_batch_subcarriers,
                                          int16_t const* in_active_ports, size_t num_tx,
                                          int16_t const* in_symbols, size_t num_subcarriers, size_t num_ofdm_symbols, size_t num_antenna,
                                          float norm_scale,
                                          int16_t const* in_h, size_t num_pilots,
                                          int32_t const* in_dmrs_ofdm_pos, size_t num_dmrs_symbols, // num_tx x num_dmrs_symbols
                                          int32_t const* in_dmrs_subcarrier_pos, size_t num_pilots_per_prb,
                                          int16_t* outputs, uint32_t num_bits_per_symbol) {
    auto& context = *context_;

    uint32_t block_size = MAX_BLOCK_LEN;
    uint32_t pilot_block_size = block_size * max_num_pilots_per_prb / 12;
    GraphWithNodes& graph_cfg = context.graphs[batch_size - 1];
    cudaGraphExec_t& graphCtx = context.records[batch_size - 1];

    size_t num_batch_pilots = (num_subcarriers > 0) ? num_batch_subcarriers * num_pilots / num_subcarriers : num_batch_subcarriers * max_num_pilots_per_prb / 12;
    size_t num_row_pilots = num_batch_pilots / max_num_dmrs_symbols;
    size_t symbol_size = 2 * num_ofdm_symbols * num_antenna;
    size_t pilot_size = 2 * num_tx * num_antenna;
    size_t llr_size = num_tx * num_ofdm_symbols * num_bits_per_symbol;

#if defined(FORCE_HOST_COPY)
    struct timespec ts_begin, ts_end;
    unsigned long long time_ns;
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_begin );

    auto* mapped_symbols = context.symbol_buffer;
    auto* mapped_h = context.h_buffer;
    auto* mapped_port_mask = (int16_t*) context.aux_buffer;
    auto* mapped_ofdm_pos = (int32_t*) (mapped_port_mask + (MAX_BATCH_SIZE * max_num_tx + 1) / 2 * 2);
    auto* mapped_subcarrier_pos = mapped_ofdm_pos + max_num_tx * max_num_dmrs_symbols;
    auto* mapped_llrs = context.llr_buffer;
    //auto* mapped_refs = context.ref_buffer;
    if (num_subcarriers > 0) {
        // in_h holds one row of channel estimates per DMRS symbol
        size_t h_row_pilots = num_pilots / num_dmrs_symbols;
        for (size_t b = 0; b < batch_size; ++b) {
            memcpy(mapped_symbols + b * num_batch_subcarriers * symbol_size, in_symbols + block_offsets[b] * symbol_size,
                   sizeof(*in_symbols) * num_batch_subcarriers * symbol_size);
            size_t pilot_offset = block_offsets[b] * h_row_pilots / num_subcarriers;
            for (size_t s = 0; s < max_num_dmrs_symbols; ++s)
                memcpy(mapped_h + (b * max_num_dmrs_symbols + s) * num_row_pilots * pilot_size,
                       in_h + (s * h_row_pilots + pilot_offset) * pilot_size,
                       sizeof(*in_h) * num_row_pilots * pilot_size);
            for (uint32_t i = 0; i < num_tx; ++i)
                mapped_port_mask[b * num_tx + i] = in_active_ports[i] ? 0x3c00 : 0; // half float 1.0
        }
        memcpy_0ext(mapped_port_mask, nullptr
                  , (batch_size * num_tx) * sizeof(*mapped_port_mask)
                  , (batch_size * max_num_tx + 1) / 2 * 2 * sizeof(*mapped_port_mask));

        memcpy_0ext((void*) mapped_ofdm_pos, in_dmrs_ofdm_pos
                  , sizeof(*in_dmrs_ofdm_pos) * num_tx * num_dmrs_symbols
                  , sizeof(*in_dmrs_ofdm_pos) * max_num_tx * max_num_dmrs_symbols);
        memcpy_0ext((void*) mapped_subcarrier_pos, in_dmrs_subcarrier_pos
                    , sizeof(*in_dmrs_subcarrier_pos) * num_tx * num_pilots_per_prb / num_dmrs_symbols
                    , sizeof(*in_dmrs_subcarrier_pos) * max_num_tx * max_num_pilots_per_prb / max_num_dmrs_symbols);
    }

    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_end );
#ifdef PRINT_TIMES
    time_ns = ts_end.tv_nsec - ts_begin.tv_nsec + 1000000000ll * (ts_end.tv_sec - ts_begin.tv_sec);
    if (cuda_time.count % 500 == 499) {
      printf("CUDA input copy runtime: %llu us %llu ns\n", time_ns / 1000, time_ns - time_ns / 1000 * 1000);
      fflush(stdout);
    }
#endif
#endif

#if !defined(FORCE_HOST_COPY)
    cudaMemcpyAsync((void*) mapped_symbols, in_symbols, sizeof(*in_symbols) * 2 * num_symbols, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync((void*) mapped_mags, in_mags, sizeof(*in_mags) * 2 * num_symbols, cudaMemcpyHostToDevice, stream);
#endif

    // graph capture
    if (!graph_cfg.graph) {
        bool recording = false;
#ifdef USE_GRAPHS
        // allow pre-allocation before recording
        if (num_subcarriers > 0) {
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            recording = true;
        }
#endif

        {
            int16_symbols_to_float16(stream, mapped_symbols, batch_size * num_batch_subcarriers * num_ofdm_symbols * num_antenna, norm_scale,
                                     (uint16_t*) context.input_buffer, 1);
            int16_symbols_to_float16(stream, mapped_h, batch_size * num_batch_pilots * num_tx * num_antenna, norm_scale,
                                     (uint16_t*) context.input_h_buffer, 1);

            assert(batch_size == 1 || num_batch_subcarriers == block_size);
            reshape_and_pad_32bit(stream, (uint32_t*) context.input_buffer, batch_size, num_batch_subcarriers, num_ofdm_symbols, num_antenna,
                                  (uint32_t*) context.batch_buffer, batch_size, block_size, max_num_ofdm_symbols, max_num_antenna);
            reshape_and_pad_32bit(stream, (uint32_t*) context.input_h_buffer, batch_size*max_num_dmrs_symbols, num_batch_pilots/max_num_dmrs_symbols, num_tx, num_antenna,
                                  (uint32_t*) context.batch_h_buffer, batch_size*max_num_dmrs_symbols, pilot_block_size/max_num_dmrs_symbols, max_num_tx, max_num_antenna);
        }

        // the converted input buffers are free again; reuse them for the planar real/imag layout
        uint32_t num_block_symbols = batch_size * block_size * max_num_ofdm_symbols * max_num_antenna;
        uint32_t num_block_pilots = batch_size * pilot_block_size * max_num_tx * max_num_antenna;
        __half* symbols_real = context.input_buffer;
        __half* symbols_imag = context.input_buffer + num_block_symbols;
        __half* h_real = context.input_h_buffer;
        __half* h_imag = context.input_h_buffer + num_block_pilots;
        split_complex_float16(stream, (uint16_t const*) context.batch_buffer, num_block_symbols, (uint16_t*) symbols_real, (uint16_t*) symbols_imag);
        split_complex_float16(stream, (uint16_t const*) context.batch_h_buffer, num_block_pilots, (uint16_t*) h_real, (uint16_t*) h_imag);

        trt_receiver_run(&context, stream, batch_size, (__half*) mapped_port_mask, max_num_tx,
                         symbols_real, symbols_imag, block_size, max_num_ofdm_symbols, max_num_antenna,
                         h_real, h_imag, pilot_block_size,
                         mapped_ofdm_pos, max_num_dmrs_symbols, // num_tx x num_dmrs_symbols
                         mapped_subcarrier_pos, max_num_pilots_per_prb,
                         context.output_buffer, num_bits_per_symbol);

        {
            assert(max_num_tx == num_tx);
            gather_transposed_llrs(stream, (int16_t const*) context.output_buffer, max_num_tx * block_size, max_num_ofdm_symbols,
                                   (int16_t*) context.decode_buffer, num_tx * num_batch_subcarriers, num_ofdm_symbols, num_bits_per_symbol, batch_size);

            float16_llrs_to_int16(stream, (uint16_t const*) context.decode_buffer, batch_size * num_tx * num_batch_subcarriers * num_ofdm_symbols,
                                  mapped_llrs, num_bits_per_symbol);
        }

#ifdef USE_GRAPHS
        if (recording) {
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph_cfg.graph));
            printf("Recorded CUDA graph with code (TID %d), stream %llX\n", (int) gettid(), (unsigned long long) stream);

            // collect all nodes
            size_t num_nodes = 0;
            CHECK_CUDA(cudaGraphGetNodes(graph_cfg.graph, nullptr, &num_nodes));
            auto all_nodes = (cudaGraphNode_t*) alloca(sizeof(cudaGraphNode_t) * num_nodes);
            CHECK_CUDA(cudaGraphGetNodes(graph_cfg.graph, all_nodes, &num_nodes));

            // collect input and output nodes
            for (unsigned int i = 0; i < 4; ++i) {
                graph_cfg.input_nodes[i] = all_nodes[i];

                cudaGraphNodeType node_t = cudaGraphNodeTypeCount;
                CHECK_CUDA(cudaGraphNodeGetType(graph_cfg.input_nodes[i], &node_t));
                assert(node_t == cudaGraphNodeTypeKernel);
                CHECK_CUDA(cudaGraphKernelNodeGetParams(graph_cfg.input_nodes[i], &graph_cfg.input_params[i]));
            }
            for (unsigned int i = 0; i < 2; ++i) {
                graph_cfg.output_nodes[i] = all_nodes[num_nodes-1-i];

                cudaGraphNodeType node_t = cudaGraphNodeTypeCount;
                CHECK_CUDA(cudaGraphNodeGetType(graph_cfg.output_nodes[i], &node_t));
                assert(node_t == cudaGraphNodeTypeKernel);
                CHECK_CUDA(cudaGraphKernelNodeGetParams(graph_cfg.output_nodes[i], &graph_cfg.output_params[i]));
            }
        }
#endif
    }

#ifdef USE_GRAPHS
    if (graph_cfg.graph && !graphCtx) {
        auto res = cudaGraphInstantiate(&graphCtx, graph_cfg.graph, 0);
        printf("Instantiated CUDA graph with code %d (TID %d)\n", (int) res, (int) gettid());
    }
    if (num_subcarriers > 0) {
        // batch sizes and norms
        *((unsigned*) graph_cfg.input_params[0].kernelParams[1]) = batch_size * num_batch_subcarriers * num_ofdm_symbols * num_antenna;
        *((float*) graph_cfg.input_params[0].kernelParams[2]) = norm_scale;
        *((unsigned*) graph_cfg.input_params[1].kernelParams[1]) = batch_size * num_batch_pilots * num_tx * num_antenna;
        *((float*) graph_cfg.input_params[1].kernelParams[2]) = norm_scale;
        // batch dimensions for reshape
        *((unsigned*) graph_cfg.input_params[2].kernelParams[1]) = batch_size;
        *((unsigned*) graph_cfg.input_params[2].kernelParams[2]) = num_batch_subcarriers;
        *((unsigned*) graph_cfg.input_params[2].kernelParams[3]) = num_ofdm_symbols;
        *((unsigned*) graph_cfg.input_params[2].kernelParams[4]) = num_antenna;
        *((unsigned*) graph_cfg.input_params[3].kernelParams[1]) = batch_size*max_num_dmrs_symbols;
        *((unsigned*) graph_cfg.input_params[3].kernelParams[2]) = num_batch_pilots/max_num_dmrs_symbols;
        *((unsigned*) graph_cfg.input_params[3].kernelParams[3]) = num_tx;
        *((unsigned*) graph_cfg.input_params[3].kernelParams[4]) = num_antenna;

        for (unsigned int i = 0; i < 4; ++i)
            cudaGraphExecKernelNodeSetParams(graphCtx, graph_cfg.input_nodes[i], &graph_cfg.input_params[i]);

        // output reshape and convert
        *((unsigned*) graph_cfg.output_params[1].kernelParams[4]) = num_tx * num_batch_subcarriers;
        *((unsigned*) graph_cfg.output_params[1].kernelParams[5]) = num_ofdm_symbols;
        *((unsigned*) graph_cfg.output_params[0].kernelParams[1]) = batch_size * num_tx * num_batch_subcarriers * num_ofdm_symbols * num_bits_per_symbol;

        for (unsigned int i = 0; i < 2; ++i)
            cudaGraphExecKernelNodeSetParams(graphCtx, graph_cfg.output_nodes[i], &graph_cfg.output_params[i]);

        cudaGraphLaunch(graphCtx, stream);
    }
#endif

#if !defined(FORCE_HOST_COPY)
    cudaMemcpyAsync(outputs, mapped_llrs, sizeof(*outputs) * batch_size * num_bits_per_symbol * num_tx * num_subcarriers * num_ofdm_symbols, cudaMemcpyDeviceToHost, stream);
#endif

#if defined(FORCE_HOST_COPY)
    CHECK_CUDA(cudaStreamSynchronize(stream));
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_begin );
    // later windows overwrite the overlap with their predecessor
    for (size_t b = 0; b < batch_size && num_subcarriers > 0; ++b)
        memcpy(outputs + block_offsets[b] * llr_size, mapped_llrs + b * num_batch_subcarriers * llr_size,
               sizeof(*outputs) * num_batch_subcarriers * llr_size);
    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_end );
#ifdef PRINT_TIMES
    time_ns = ts_end.tv_nsec - ts_begin.tv_nsec + 1000000000ll * (ts_end.tv_sec - ts_begin.tv_sec);
    if (cuda_time.count % 500 == 499) {
      printf("CUDA output copy runtime: %llu us %llu ns\n", time_ns / 1000, time_ns - time_ns / 1000 * 1000);
      fflush(stdout);
    }
#endif
#endif
}

extern "C" void trt_receiver_decode(TRTContext* context_, cudaStream_t stream, int16_t const* in_active_ports, size_t num_tx,
                                          int16_t const* in_symbols, size_t num_subcarriers, size_t num_ofdm_symbols, size_t num_antenna,
                                          float norm_scale,
                                          int16_t const* in_h, size_t num_pilots,
                                          int32_t const* in_dmrs_ofdm_pos, size_t num_dmrs_symbols, // num_tx x num_dmrs_symbols
                                          int32_t const* in_dmrs_subcarrier_pos, size_t num_pilots_per_prb,
                                          int16_t* outputs, uint32_t num_bits_per_symbol) {
    auto& context = context_ ? *context_ : trt_receiver_init_context(0);
    if (context_ && stream == 0)
        stream = context_->default_stream;

    // Fail gracefully if the engine/execution context never came up. The block
    // loop below writes into context device buffers that are only allocated
    // once the context is valid, so bail out before touching them.
    if (!context.trt) {
        fprintf(stderr, "TensorRT: execution context unavailable; skipping receiver decode\n");
        fflush(stderr);
        return;
    }

    struct timespec ts_begin, ts_end;
    unsigned long long time_ns;

    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_begin );

    // full blocks only; the last block ends at the allocation edge and may overlap its predecessor
    size_t num_blocks = (num_subcarriers + MAX_BLOCK_LEN - 1) / MAX_BLOCK_LEN;
    size_t num_batch_subcarriers = std::min(num_subcarriers, (size_t) MAX_BLOCK_LEN);
    size_t block_offsets[MAX_BATCH_SIZE];
    for (size_t first_block = 0; first_block < num_blocks; first_block += max_batch_size) {
        size_t batch_size = std::min(num_blocks - first_block, (size_t) max_batch_size);
        for (size_t b = 0; b < batch_size; ++b)
            block_offsets[b] = std::min((first_block + b) * MAX_BLOCK_LEN, num_subcarriers - num_batch_subcarriers);

        trt_receiver_decode_block(&context, stream,
                                  batch_size, block_offsets, num_batch_subcarriers,
                                  in_active_ports, num_tx, // todo: convert port mask
                                  in_symbols, num_subcarriers, num_ofdm_symbols, num_antenna,
                                  norm_scale,
                                  in_h, num_pilots,
                                  in_dmrs_ofdm_pos, num_dmrs_symbols, // num_tx x num_dmrs_symbols
                                  in_dmrs_subcarrier_pos, num_pilots_per_prb,
                                  outputs, num_bits_per_symbol);
    }

#if !(defined(FORCE_HOST_COPY))
    // synchronize if not already done for host copy
    cudaStreamSynchronize(stream);
#endif

    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_end );

#ifdef PRINT_TIMES
    time_ns = ts_end.tv_nsec - ts_begin.tv_nsec + 1000000000ll * (ts_end.tv_sec - ts_begin.tv_sec);
    unsigned message_count = add_measurement(cuda_time, time_ns);
    if (message_count % 500 == 499) {
      time_ns = cuda_time.total_ns / cuda_time.count;
      printf("CUDA sync runtime: %llu us %llu ns\n", time_ns / 1000, time_ns - time_ns / 1000 * 1000);
      fflush(stdout);
      memset(&cuda_time, 0, sizeof(cuda_time));
    }
#endif
}

TRTContext& trt_receiver_init_context(int make_stream) {
    auto& context = thread_context;
    printf("Requesting TRT context %d\n", (int) gettid());
    if (context.trt) // lazy
        return context;

    printf("Initializing TRT context (TID %d)\n", (int) gettid());
    // Guard against a null engine (failed/incompatible plan). Calling a method
    // on a null engine here is what previously segfaulted the process. Leave
    // context.trt as nullptr so callers skip inference gracefully.
    if (!engine) {
        fprintf(stderr, "TensorRT: no engine available; cannot create execution context\n");
        fflush(stderr);
        return context;
    }
#if NV_TENSORRT_MAJOR >= 10
    context.trt = engine->createExecutionContext(ExecutionContextAllocationStrategy::kSTATIC);
#else
    context.trt = engine->createExecutionContextWithoutDeviceMemory();
    size_t preallocSize = engine->getDeviceMemorySize();
    void* preallocMem;
    printf("Prealloc result %d for size %llu Kb\n", (int) cudaMalloc(&preallocMem, preallocSize), (unsigned long long) preallocSize / 1024);
    context.trt->setDeviceMemory(preallocMem);
#endif

    if (make_stream) {
        int highPriority = 0;
        if (cudaDeviceGetStreamPriorityRange(NULL, &highPriority))
            printf("CUDA stream priorities unsupported, %s:%d", __FILE__, __LINE__);
        CHECK_CUDA(cudaStreamCreateWithPriority(&context.default_stream, cudaStreamNonBlocking, highPriority));

        cudaStreamAttrValue attr = {};
        attr.syncPolicy = cudaSyncPolicyYield;
        cudaStreamSetAttribute(context.default_stream, cudaStreamAttributeSynchronizationPolicy, &attr);
    }

    for (uint32_t b = 0; b < MAX_BATCH_SIZE; ++b)
        context.trt_by_batch[b] = context.trt;
#if NV_TENSORRT_MAJOR >= 10
    // one context per optimization profile; a batch size uses its static
    // profile if the plan has one, otherwise the last (dynamic) profile
    int32_t num_profiles = engine->getNbOptimizationProfiles();
    std::vector<IExecutionContext*> profile_contexts(num_profiles, context.trt);
    for (int32_t p = 1; p < num_profiles; ++p) {
        profile_contexts[p] = engine->createExecutionContext(ExecutionContextAllocationStrategy::kSTATIC);
        profile_contexts[p]->setOptimizationProfileAsync(p, context.default_stream);
    }
    CHECK_CUDA(cudaStreamSynchronize(context.default_stream));
    for (uint32_t b = 1; b <= max_batch_size; ++b) {
        int32_t selected = num_profiles - 1;
        for (int32_t p = 0; p < num_profiles; ++p) {
            if (engine->getProfileShape("received_real", p, OptProfileSelector::kMIN).d[0] == b &&
                engine->getProfileShape("received_real", p, OptProfileSelector::kMAX).d[0] == b) {
                selected = p;
                break;
            }
        }
        context.trt_by_batch[b - 1] = profile_contexts[selected];
    }
#endif

    cudaMalloc((void**) &context.input_buffer, sizeof(*context.input_buffer) * 2 * MAX_BATCH_SIZE * MAX_BLOCK_LEN * max_num_ofdm_symbols * max_num_antenna);
    cudaMalloc((void**) &context.input_h_buffer, sizeof(*context.input_h_buffer) * 2 * MAX_BATCH_SIZE * MAX_BLOCK_LEN/12 * max_num_pilots_per_prb * max_num_tx * max_num_antenna);
    cudaMalloc((void**) &context.batch_buffer, sizeof(*context.batch_buffer) * 2 * MAX_BATCH_SIZE * MAX_BLOCK_LEN * max_num_ofdm_symbols * max_num_antenna);
    cudaMalloc((void**) &context.batch_h_buffer, sizeof(*context.batch_h_buffer) * 2 * MAX_BATCH_SIZE * MAX_BLOCK_LEN/12 * max_num_pilots_per_prb * max_num_tx * max_num_antenna);
    cudaMalloc((void**) &context.output_buffer, sizeof(*context.output_buffer) * MAX_BITS_PER_SYMBOL * MAX_BATCH_SIZE * MAX_BLOCK_LEN * max_num_tx * max_num_ofdm_symbols);
    cudaMalloc((void**) &context.decode_buffer, sizeof(*context.decode_buffer) * MAX_BITS_PER_SYMBOL * MAX_BATCH_SIZE * MAX_BLOCK_LEN * max_num_tx * max_num_ofdm_symbols);

  #ifdef FORCE_HOST_COPY
    #define DEVICE_IO_ALLOC cudaHostAlloc // cudaMallocManaged(p, s, cudaMemAttachHost)
  #else
    #define DEVICE_IO_ALLOC(p, s, f) cudaMalloc(p, s)
  #endif
    DEVICE_IO_ALLOC((void**) &context.symbol_buffer, sizeof(*context.symbol_buffer) * 2 * MAX_BATCH_SIZE * MAX_BLOCK_LEN * max_num_ofdm_symbols * max_num_antenna, cudaHostAllocMapped | cudaHostAllocWriteCombined);
    DEVICE_IO_ALLOC((void**) &context.h_buffer, sizeof(*context.h_buffer) * 2 * MAX_BATCH_SIZE * MAX_BLOCK_LEN/12 * max_num_pilots_per_prb * max_num_ofdm_symbols * max_num_antenna, cudaHostAllocMapped | cudaHostAllocWriteCombined);
    DEVICE_IO_ALLOC((void**) &context.aux_buffer, sizeof(*context.aux_buffer) * max_num_tx * (MAX_BATCH_SIZE + max_num_dmrs_symbols + max_num_pilots_per_prb / max_num_dmrs_symbols), cudaHostAllocMapped | cudaHostAllocWriteCombined);
    DEVICE_IO_ALLOC((void**) &context.llr_buffer, sizeof(*context.llr_buffer) * MAX_BITS_PER_SYMBOL * MAX_BATCH_SIZE * MAX_BLOCK_LEN * max_num_tx * max_num_ofdm_symbols, cudaHostAllocMapped);
    //DEVICE_IO_ALLOC((void**) &context.ref_buffer, sizeof(*context.ref_buffer) * 2 * MAX_BLOCK_LEN * max_num_tx * max_num_ofdm_symbols * max_num_antenna, cudaHostAllocMapped);
  #undef DEVICE_IO_ALLOC

#ifdef USE_GRAPHS
    // record one graph per batch size
    std::vector<int16_t> in_symbols(MAX_BATCH_SIZE * MAX_BLOCK_LEN * 14 * 16);
    std::vector<int16_t> in_h(MAX_BATCH_SIZE * MAX_BLOCK_LEN * 4 * 2 * 16);
    std::vector<int16_t> outputs(MAX_BATCH_SIZE * MAX_BITS_PER_SYMBOL * MAX_BLOCK_LEN * 14 * 2);
    int16_t in_active_ports[2 * 2] = { 1, 1 };
    int32_t in_dmrs_ofdm_pos[2 * 6] = { 0, 2, 4, 6, 8, 10 };
    int32_t in_dmrs_subcarrier_pos[2 * 7] = { 0, 2, 4, 6, 8, 10, 12 };
    size_t block_offsets[MAX_BATCH_SIZE];
    for (size_t b = 0; b < MAX_BATCH_SIZE; ++b)
        block_offsets[b] = b * MAX_BLOCK_LEN;
    size_t num_bits_per_symbol = 4;
    for (size_t batch_size = 1; batch_size <= max_batch_size; ++batch_size) {
        size_t num_subcarriers = batch_size * MAX_BLOCK_LEN;

        // pre-allocate, then record
        for (int a = 0; a < 50; ++a) { // run the graph a couple of times to trigger re-optimizers
            trt_receiver_decode_block(&context, context.default_stream,
                                      batch_size, block_offsets, MAX_BLOCK_LEN,
                                      in_active_ports, 1,
                                      in_symbols.data(), a ? num_subcarriers : 0, max_num_ofdm_symbols, max_num_antenna,
                                      1.0f,
                                      in_h.data(), (a ? num_subcarriers : 0) * max_num_pilots_per_prb / 12,
                                      in_dmrs_ofdm_pos, max_num_dmrs_symbols,
                                      in_dmrs_subcarrier_pos, max_num_pilots_per_prb / max_num_dmrs_symbols,
                                      outputs.data(), num_bits_per_symbol);
        }
    }
#endif
    return context;
}

extern "C" TRTContext* trt_receiver_init(int make_stream) {
    if (runtime)  // lazy, global
        return &trt_receiver_init_context(make_stream);

    printf("Initializing TRT runtime %d\n", (int) gettid());
    runtime = createInferRuntime(logger);
    
    // Check PLAN_POSTFIX environment variable to use alternative plan file
    // PLAN_POSTFIX defaults to empty, can be set to ".host" or other value
    std::string weight_file = trt_weight_file;
    const char* plan_postfix = std::getenv("PLAN_POSTFIX");
    if (plan_postfix && plan_postfix[0] != '\0') {
        // Insert postfix before .plan extension
        size_t pos = weight_file.rfind(".plan");
        if (pos != std::string::npos) {
            weight_file = weight_file.substr(0, pos) + plan_postfix + ".plan";
        }
    }
    
    printf("Loading TRT engine %s\n", weight_file.c_str());
    std::vector<char> modelData = readModelFromFile(weight_file.c_str());
    engine = runtime->deserializeCudaEngine(modelData.data(), modelData.size());
    if (!engine) {
        fprintf(stderr, "TensorRT: failed to deserialize engine from '%s' "
                        "(missing, empty, or built with an incompatible TensorRT version)\n",
                weight_file.c_str());
        fflush(stderr);
    } else {
        Dims max_dims = engine->getProfileShape("received_real", engine->getNbOptimizationProfiles() - 1, OptProfileSelector::kMAX);
        if (max_dims.nbDims > 0)
            max_batch_size = (uint32_t) std::max(std::min((int64_t) MAX_BATCH_SIZE, (int64_t) max_dims.d[0]), (int64_t) 1);
        printf("TRT engine supports %u blocks per inference\n", max_batch_size);
    }

    return &trt_receiver_init_context(make_stream);
}

#ifdef ENABLE_NANOBIND

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

namespace nanobind::detail {
    template <> struct dtype_traits<__half> {
        static constexpr dlpack::dtype value {
            (uint8_t) dlpack::dtype_code::Float, // type code
            16, // size in bits
            1   // lanes (simd), usually set to 1
        };
        static constexpr auto name = const_name("float16");
    };
}

NB_MODULE(trt_receiver, m) {
    m.def("run_nrx", [](const nb::ndarray<__half, nb::shape<1, -1, -1, -1>, nb::device::cpu>& symbols_real,
                        const nb::ndarray<__half, nb::shape<1, -1, -1, -1>, nb::device::cpu>& symbols_imag,
                        const nb::ndarray<__half, nb::shape<1, -1, -1, -1>, nb::device::cpu>& h_real,
                        const nb::ndarray<__half, nb::shape<1, -1, -1, -1>, nb::device::cpu>& h_imag,
                        const nb::ndarray<__half, nb::shape<1, -1>, nb::device::cpu>& active_ports,
                        const nb::ndarray<int32_t, nb::shape<-1, -1>, nb::device::cpu>& dmrs_pos,
                        const nb::ndarray<int32_t, nb::shape<-1, -1>, nb::device::cpu>& subcarrier_pos,
                        uint32_t bits_per_symbol) {
        auto* context = trt_receiver_init(1); // lazy

        __half *data = nullptr;
        size_t num_llrs = symbols_real.shape(0) * symbols_real.shape(1) * symbols_real.shape(2) * bits_per_symbol * active_ports.shape(1);
        cudaMallocManaged((void**) &data, std::max(sizeof(*data) * num_llrs, (size_t) 16));
        memset(data, 0, sizeof(*data) * num_llrs);
        nb::capsule owner(data, [](void *p) noexcept { cudaFree(p); });

        auto map = [](auto const& array) {
            cudaHostRegister(array.data(), sizeof(*array.data()) * array.size(), cudaHostRegisterDefault);
            decltype(array.data()) mapped = nullptr;
            cudaHostGetDevicePointer((void**) &mapped, (void*) array.data(), 0);
            return mapped;
        };
        __half const *mappedSymbolsReal = map(symbols_real);
        __half const *mappedSymbolsImag = map(symbols_imag);
        __half const *mappedHReal = map(h_real);
        __half const *mappedHImag = map(h_imag);
        __half const *mappedPorts = map(active_ports);
        int32_t const *mappedDMRSPos = map(dmrs_pos);
        int32_t const *mappedSubcarrierPos = map(subcarrier_pos);

        trt_receiver_run(context, 0,
                         1, mappedPorts, active_ports.shape(1),
                         mappedSymbolsReal, mappedSymbolsImag, symbols_real.shape(1), symbols_real.shape(2), symbols_real.shape(3),
                         mappedHReal, mappedHImag, h_real.shape(1),
                         mappedDMRSPos, dmrs_pos.shape(1),
                         mappedSubcarrierPos, subcarrier_pos.shape(1) * dmrs_pos.shape(1),
                         data, bits_per_symbol);
        cudaStreamSynchronize(context->default_stream);

        cudaHostUnregister(symbols_real.data());
        cudaHostUnregister(symbols_imag.data());
        cudaHostUnregister(h_real.data());
        cudaHostUnregister(h_imag.data());
        cudaHostUnregister(active_ports.data());
        cudaHostUnregister(dmrs_pos.data());
        cudaHostUnregister(subcarrier_pos.data());

        return nb::ndarray<nb::numpy, __half>(data,
            {symbols_real.shape(0), bits_per_symbol, active_ports.shape(1), symbols_real.shape(1), symbols_real.shape(2)}, owner);
    });
    m.def("decode", [](const nb::ndarray<int16_t, nb::shape<1, -1, -1, -1, 2>, nb::device::cpu>& symbols,
                       const nb::ndarray<int16_t, nb::shape<1, -1, -1, -1, 2>, nb::device::cpu>& h,
                       float norm_scale,
                       const nb::ndarray<int16_t, nb::shape<1, -1>, nb::device::cpu>& active_ports,
                       const nb::ndarray<int32_t, nb::shape<-1, -1>, nb::device::cpu>& dmrs_pos,
                       const nb::ndarray<int32_t, nb::shape<-1, -1>, nb::device::cpu>& subcarrier_pos,
                       uint32_t bits_per_symbol) {
        auto* context = trt_receiver_init(1); // lazy

        int16_t *data = nullptr;
        size_t num_llrs = symbols.shape(0) * symbols.shape(1) * symbols.shape(2) * bits_per_symbol * active_ports.shape(1);
        cudaMallocManaged((void**) &data, std::max(sizeof(*data) * num_llrs, (size_t) 16));
        memset(data, 0, sizeof(*data) * num_llrs);
        nb::capsule owner(data, [](void *p) noexcept { cudaFree(p); });

        trt_receiver_decode(context, 0,
                            active_ports.data(), active_ports.shape(1),
                            symbols.data(), symbols.shape(1), symbols.shape(2), symbols.shape(3),
                            norm_scale,
                            h.data(), h.shape(1),
                            dmrs_pos.data(), dmrs_pos.shape(1),
                            subcarrier_pos.data(), subcarrier_pos.shape(1) * dmrs_pos.shape(1),
                            data, bits_per_symbol);

        return nb::ndarray<nb::numpy, int16_t>(data,
            {symbols.shape(0), active_ports.shape(1) * symbols.shape(1), symbols.shape(2), bits_per_symbol}, owner);
    });
}

#endif
