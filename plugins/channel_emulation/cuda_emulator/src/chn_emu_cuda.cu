/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#include <cstring>
#include <cstdio>
#include <cmath>
#include <random>
#include <chrono>
#include <unistd.h>
#include <time.h>
#include <cassert>
#include <cstdlib>
#include <pthread.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuComplex.h>

#include "chn_emu_cuda.h"
#include "slot_profile.h"

// --- CUDA/cuBLAS Error Checking Macro ---
#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#ifdef __aarch64__
#define USE_128BIT
#endif

#define TIMESTAMP_CLOCK_SOURCE CLOCK_MONOTONIC

static int g_num_taps = 0; // Number of taps per CIR
static int g_num_symbols_per_slot = 0; // Number of OFDM symbols per slot
static float g_sigma_scaling = 0.0f; // Noise standard deviation scaling factor
static float g_sigma_max = 0.0f; // Maximum noise standard deviation
static int g_cir_entry_size_bytes = 0; // Size of each CIR entry in bytes

extern "C" void chn_emu_cuda_set_sigma_scaling(float val) { g_sigma_scaling = val; }
extern "C" void chn_emu_cuda_set_sigma_max(float val) { g_sigma_max = val; }

// Buffers used for channel emulation
struct ThreadContext {
    cudaStream_t stream = 0;

    // Channel inputs
    short2 *x = NULL;

    // Channel outputs
    short2 *y = NULL;
    short2 *host_y = NULL;

    // Storage for the channel impulse response on the device
    void *cir = NULL;

    SlotProfile *profile = nullptr;
    cudaEvent_t start_event = nullptr, end_event = nullptr;

    // list of thread contexts for shutdown
    ThreadContext* next_initialized_context = nullptr;
};
static __thread ThreadContext* thread_context = nullptr;

static std::atomic<ThreadContext*> initialized_thread_contexts{nullptr};
static struct timespec ts_init_complete;

// Opt in with SRK_CHN_EMU_PROFILE=1. No event recording or reporting thread
// in normal operation. Contexts remain alive until the reporter has joined.
static std::atomic<bool> profiling{false};
static pthread_t reporter;

static void *report_profiles(void *) {
    sched_param param{};
    pthread_setschedparam(pthread_self(), SCHED_OTHER, &param);
    while (profiling.load()) {
        usleep(50000);
        for (auto *ctx = initialized_thread_contexts.load(); ctx; ctx = ctx->next_initialized_context) {
            if (ctx->profile) ctx->profile->report(false);
        }
    }
    return nullptr;
}

// Pool of noise samples to add to the signal
static cuComplex *noise_pool = NULL;
// Index of the noise sample to add to the signal
static unsigned int noise_idx = 0;

#define USE_SHARED_MEMORY
//#define ENABLE_DGX_OPTIMIZATIONS

#ifdef USE_SHARED_MEMORY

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

// START marker-plugin
int32_t chn_emu_cuda_init_thread(void)
{
    if (thread_context) return 0;
    thread_context = new ThreadContext();
    ThreadContext& context = *thread_context;

    printf("Initializing channel emulator context (TID %d)\n", (int) gettid());
    fflush(stdout);

    int highPriority = 0;
    if (cudaDeviceGetStreamPriorityRange(NULL, &highPriority))
        printf("CUDA stream priorities unsupported, %s:%d", __FILE__, __LINE__);
    CHECK_CUDA(cudaStreamCreateWithPriority(&context.stream, cudaStreamNonBlocking, highPriority));

    cudaStreamAttrValue attr = {};
    attr.syncPolicy = cudaSyncPolicyYield;
    cudaStreamSetAttribute(context.stream, cudaStreamAttributeSynchronizationPolicy, &attr);

    // Allocate pinned memory for the channel outputs on the host
    CHECK_CUDA(cudaMallocStaging(&context.y, MAX_SAMPLES_PER_SLOT * sizeof(short2), cudaHostAllocMapped));
#ifndef USE_SHARED_MEMORY
    context.host_y = (short2*) malloc(MAX_SAMPLES_PER_SLOT * sizeof(short2));
#endif

    // Allocate memory for the channel inputs on the device
    // We allocate MAX_TAP_DELAY - 1 more samples than the number of samples per slot to
    // simulate inter-symbol interference through the channel time-domain convolution.
    CHECK_CUDA(cudaMallocStaging(&context.x, (MAX_SAMPLES_PER_SLOT + MAX_TAP_DELAY - 1) * sizeof(short2), cudaHostAllocMapped | cudaHostAllocWriteCombined));

    CHECK_CUDA(cudaMallocStaging(&context.cir, g_num_symbols_per_slot * g_cir_entry_size_bytes, cudaHostAllocMapped | cudaHostAllocWriteCombined));

    if (profiling.load()) {
        context.profile = new SlotProfile{};
        CHECK_CUDA(cudaEventCreate(&context.start_event));
        CHECK_CUDA(cudaEventCreate(&context.end_event));
    }
    // Publish only after both the context and its list link are initialized.
    context.next_initialized_context = initialized_thread_contexts.load();
    while (!initialized_thread_contexts.compare_exchange_weak(context.next_initialized_context, &context)) {}

    return 0;
}

int32_t chn_emu_cuda_init(int num_taps, int num_symbols_per_slot, float sigma_scaling, float sigma_max) {

    assert(num_taps <= MAX_TAP_DELAY);

    g_num_taps = num_taps;
    g_num_symbols_per_slot = num_symbols_per_slot;
    g_sigma_scaling = sigma_scaling;
    g_sigma_max = sigma_max;

    // Each entry for a single CIR consists of:
    // - 1 float for the CIR norm
    // - num_taps*2 float for the channel coefficients
    // - num_taps int for the tap indices
    g_cir_entry_size_bytes = sizeof(float)
                             + num_taps * sizeof(float) * 2
                             + num_taps * sizeof(uint16_t);
    // Pad to 4-byte alignment for proper GPU memory access
    g_cir_entry_size_bytes = (g_cir_entry_size_bytes + 3) & ~3;

    CHECK_CUDA(cudaMalloc(&noise_pool, NOISE_POOL_SIZE * sizeof(cuComplex)));

    // Initialize the noise pool
    cuComplex* h_noise_pool = (cuComplex*) malloc(NOISE_POOL_SIZE * sizeof(cuComplex));
    unsigned seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 generator(seed);
    std::normal_distribution<float> distribution(0.0f, sqrtf(0.5f));
    for (int i = 0; i < NOISE_POOL_SIZE; i++) {
        h_noise_pool[i].x = distribution(generator);
        h_noise_pool[i].y = distribution(generator);
    }
    CHECK_CUDA(cudaMemcpy(noise_pool, h_noise_pool, NOISE_POOL_SIZE * sizeof(cuComplex), cudaMemcpyHostToDevice));
    free(h_noise_pool);
    h_noise_pool = NULL;

    const char *profile = std::getenv("SRK_CHN_EMU_PROFILE");
    if (profile && strcmp(profile, "1") == 0) {
        profiling.store(true);
        if (pthread_create(&reporter, nullptr, report_profiles, nullptr) != 0) {
            profiling.store(false);
            fprintf(stderr, "Could not start channel emulator profiler\n");
        }
    }
    int result = chn_emu_cuda_init_thread();

    clock_gettime( TIMESTAMP_CLOCK_SOURCE, &ts_init_complete );
    return result;
}

int32_t chn_emu_cuda_shutdown(void)
{
    cudaDeviceSynchronize();

    if (profiling.exchange(false))
        pthread_join(reporter, nullptr);
    auto *context = initialized_thread_contexts.exchange(nullptr);
    while (context) {
        auto *next = context->next_initialized_context;
        if (context->profile) {
            context->profile->report(true);
            delete context->profile;
            cudaEventDestroy(context->start_event);
            cudaEventDestroy(context->end_event);
        }
        if (context->stream)
            cudaStreamDestroy(context->stream);

        // Free the shared and host memory
        CHECK_CUDA(cudaFreeStaging(context->x));
        CHECK_CUDA(cudaFreeStaging(context->y));
        CHECK_CUDA(cudaFreeStaging(context->cir));
        free(context->host_y);
        delete context;
        context = next;
    }
    thread_context = nullptr;

    // Free the device memory
    CHECK_CUDA(cudaFree(noise_pool));
    noise_pool = NULL;

    return 0;
}

constexpr int TAP_KERNEL_BLOCK = 256;

__device__ inline short2 pack_iq(cuComplex v) {
    // Match the original host conversion: truncate toward zero, not nearest.
    return make_short2(__float2int_rz(v.x), __float2int_rz(v.y));
}

template<int FixedTaps>
__global__ void tapped_delay_line_kernel(short2 *__restrict__ y,
                                         const short2 *__restrict__ x,
                                         const cuComplex *__restrict__ noise,
                                         const void *__restrict__ cir,
                                         int samples_per_slot, int num_taps,
                                         int samples_first_symbol, int samples_other_symbols,
                                         float sigma_scaling, float sigma_max,
                                         int cir_entry_size_bytes) {
    constexpr int history = MAX_TAP_DELAY - 1;
    const int base = blockIdx.x * TAP_KERNEL_BLOCK;
    const int s = base + threadIdx.x;
    const int taps = FixedTaps ? FixedTaps : num_taps;
    const short2 *input = x;
    int index = s + history;
    __shared__ short2 tile[TAP_KERNEL_BLOCK + history];
    if (FixedTaps) {
        // Adjacent outputs share almost all their inputs. Load the tile and
        // its history once, including for a partially filled final block.
        const int count = min(TAP_KERNEL_BLOCK, samples_per_slot - base) + history;
        for (int i = threadIdx.x; i < count; i += TAP_KERNEL_BLOCK)
            tile[i] = x[base + i];
        __syncthreads();
        input = tile;
        index -= base;
    }
    if (s >= samples_per_slot) return;

    const int symbol = s < samples_first_symbol ? 0 : 1 + (s - samples_first_symbol) / samples_other_symbols;
    const auto *entry = static_cast<const uint8_t *>(cir) + symbol * cir_entry_size_bytes;
    const auto *norm = reinterpret_cast<const float *>(entry);
    const auto *coeff = norm + 1;
    const auto *delays = reinterpret_cast<const uint16_t *>(coeff + 2 * taps);
    cuComplex sum = make_cuComplex(0.f, 0.f);
    #pragma unroll 4
    for (int l = 0; l < taps; ++l) {
        const int delay = delays[l];
        if (delay >= MAX_TAP_DELAY) {
            // The original prefilled output contained unscaled noise here.
            y[s] = pack_iq(noise[s]);
            return;
        }
        const short2 v = input[index - delay];
        const cuComplex h = make_cuComplex(coeff[2*l], coeff[2*l + 1]);
        sum = cuCaddf(sum, cuCmulf(h, make_cuComplex(v.x, v.y)));
    }
    const float sigma = sigma_scaling / *norm;
    const float noise_std = sigma > sigma_max ? sigma_max : sigma;
    y[s] = pack_iq(cuCaddf(cuCmulf(noise[s], make_cuComplex(noise_std, 0.f)), sum));
}

#ifdef USE_SHARED_MEMORY
#define hostMemcpy(dst, src, size, hint, stream) \
	memcpy(dst, src, size)
#else
#define hostMemcpy(dst, src, size, hint, stream) \
	CHECK_CUDA(cudaMemcpyAsync(dst, src, size, hint, stream))
#endif

void chn_emu_cuda_compute(void *data,
                          int samples_per_slot,
                          int samples_per_frame,
                          int samples_first_symbol,
                          int samples_other_symbols,
                          int data_offset,
                          const char *direction,
                          const void* cir)
{
    assert(samples_per_slot <= MAX_SAMPLES_PER_SLOT);

    const uint64_t begin = SlotProfile::now_ns();
#ifndef ENABLE_NANOBIND
    // time backoff until system runs stably (disabled for Python testing)
    if (static_cast<uint64_t>(ts_init_complete.tv_sec + 10) > begin / 1000000000)
        return;
#endif

    short2 *data_as_short2 = (short2 *)data;

    if (!thread_context) chn_emu_cuda_init_thread(); // note: currently no way to initialize L1 threads calling in
    ThreadContext& context = *thread_context;
    cudaStream_t cuda_stream = context.stream;
    short2 *d_x = context.x;

    // Read the same noise window directly in the kernel instead of first
    // copying a slot of float2 samples into the output buffer.
    unsigned int noise_offset = __atomic_fetch_add(&noise_idx, 1, __ATOMIC_RELAXED);
    noise_offset = (noise_offset * 5237U) % (NOISE_POOL_SIZE - samples_per_slot);

    hostMemcpy(context.cir, cir, g_num_symbols_per_slot * g_cir_entry_size_bytes, cudaMemcpyHostToDevice, cuda_stream);

    // For channel inputs, we assume that `data` is a circular buffer
    const int x_chunk_size = samples_per_slot + MAX_TAP_DELAY - 1;
    const int start_sample_x = (data_offset - MAX_TAP_DELAY + 1 + samples_per_frame) % samples_per_frame;
    const int end_sample_x = (data_offset + samples_per_slot - 1 + samples_per_frame) % samples_per_frame;
    if (start_sample_x <= end_sample_x) {
        hostMemcpy(d_x, data_as_short2 + start_sample_x, x_chunk_size * sizeof(short2), cudaMemcpyHostToDevice, cuda_stream);
    } else {
        const int first_part_size = samples_per_frame - start_sample_x;
        const int second_part_size = x_chunk_size - first_part_size;
        assert(second_part_size + first_part_size == x_chunk_size);
        hostMemcpy(d_x, data_as_short2 + start_sample_x, first_part_size * sizeof(short2), cudaMemcpyHostToDevice, cuda_stream);
        hostMemcpy(d_x + first_part_size, data_as_short2, second_part_size * sizeof(short2), cudaMemcpyHostToDevice, cuda_stream);
   }

    uint64_t submitted = 0;
    if (context.profile) {
        submitted = SlotProfile::now_ns();
        CHECK_CUDA(cudaEventRecord(context.start_event, cuda_stream));
    }

    const int grid_size = (samples_per_slot + TAP_KERNEL_BLOCK - 1) / TAP_KERNEL_BLOCK;
    auto kernel = g_num_taps == 48 ? tapped_delay_line_kernel<48> : tapped_delay_line_kernel<0>;
    kernel<<<grid_size, TAP_KERNEL_BLOCK, 0, cuda_stream>>>(context.y, d_x, noise_pool + noise_offset,
        context.cir, samples_per_slot, g_num_taps, samples_first_symbol, samples_other_symbols,
        g_sigma_scaling, g_sigma_max, g_cir_entry_size_bytes);
    // Check for any errors launched by the kernel
    CHECK_CUDA(cudaGetLastError());
    if (context.profile)
        CHECK_CUDA(cudaEventRecord(context.end_event, cuda_stream));

#ifdef USE_SHARED_MEMORY
    const short2 *h_y = context.y;
#else
    short2 *h_y = context.host_y;
    CHECK_CUDA(cudaMemcpyAsync(h_y, context.y, samples_per_slot * sizeof(short2), cudaMemcpyDeviceToHost, cuda_stream));
#endif

    // RX and TX both need the processed slot before returning to the radio.
    CHECK_CUDA(cudaStreamSynchronize(cuda_stream));
    const uint64_t ready = context.profile ? SlotProfile::now_ns() : 0;

    // Packed IQ is ready to copy, including a slot spanning the frame boundary.
    const int start_sample_y = (data_offset + samples_per_frame) % samples_per_frame;
    const int first = std::min(samples_per_slot, samples_per_frame - start_sample_y);
    memcpy(data_as_short2 + start_sample_y, h_y, first * sizeof(short2));
    if (first < samples_per_slot)
        memcpy(data_as_short2, h_y + first, (samples_per_slot - first) * sizeof(short2));

    if (context.profile) {
        const uint64_t done = SlotProfile::now_ns();
        float elapsed_ms;
        CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, context.start_event, context.end_event));
        const float gpu_us = elapsed_ms * 1000.f;
        // Residual includes submission, queueing and host wakeup. It is not
        // pure scheduling time: GPU events can also span context switches.
        const float residual = std::max(0.f, (ready - submitted) * .001f - gpu_us);
        context.profile->record({(submitted - begin) * .001f, gpu_us, residual,
                                 (done - ready) * .001f, (done - begin) * .001f,
                                 strcmp(direction, "tx") == 0});
    }
}

#ifdef ENABLE_NANOBIND

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <vector>

namespace nb = nanobind;

NB_MODULE(chn_emu_cuda, m) {
    m.def("init", [](int num_taps, int num_symbols_per_slot, float sigma_scaling, float sigma_max) {
        return chn_emu_cuda_init(num_taps, num_symbols_per_slot, sigma_scaling, sigma_max);
    }, "Initialize the channel emulator");

    m.def("shutdown", []() {
        return chn_emu_cuda_shutdown();
    }, "Shutdown the channel emulator");

    m.def("compute", [](
        nb::ndarray<int16_t, nb::shape<-1, 2>, nb::device::cpu>& data,  // IQ samples as [N, 2]
        nb::ndarray<float, nb::shape<-1>, nb::device::cpu>& cir_norms,
        nb::ndarray<float, nb::shape<-1, 2>, nb::device::cpu>& cir_taps,  // CIR as [num_taps*num_symbols, 2] (real, imag)
        nb::ndarray<uint16_t, nb::shape<-1>, nb::device::cpu>& tap_indices,
        int samples_per_slot,
        int samples_per_frame,
        int samples_first_symbol,
        int samples_other_symbols,
        int data_offset
    ) {
        // Get dimensions
        int num_symbols = cir_norms.shape(0);
        int total_taps = tap_indices.shape(0);
        int num_taps_per_symbol = total_taps / num_symbols;

        // Calculate the size of each CIR entry (packed format)
        // Format: [norm (float)] [taps real/imag (float*2*num_taps)] [tap_indices (uint16_t*num_taps)]
        size_t cir_entry_size = sizeof(float)
                                + num_taps_per_symbol * sizeof(float) * 2
                                + num_taps_per_symbol * sizeof(uint16_t);
        // Pad to 4-byte alignment
        cir_entry_size = (cir_entry_size + 3) & ~3;

        // Allocate packed CIR data buffer
        std::vector<uint8_t> packed_cir(num_symbols * cir_entry_size);

        const float* taps_ptr = reinterpret_cast<const float*>(cir_taps.data());
        const uint16_t* indices_ptr = tap_indices.data();
        const float* norms_ptr = reinterpret_cast<const float*>(cir_norms.data());

        // Pack the CIR data for each symbol
        for (int sym = 0; sym < num_symbols; sym++) {
            uint8_t* entry_ptr = packed_cir.data() + sym * cir_entry_size;

            // Write norm (noise_std for this symbol)
            *reinterpret_cast<float*>(entry_ptr) = norms_ptr[sym];
            entry_ptr += sizeof(float);

            // Write taps (interleaved real/imag)
            memcpy(entry_ptr, taps_ptr + sym * num_taps_per_symbol * 2, num_taps_per_symbol * sizeof(float) * 2);
            entry_ptr += num_taps_per_symbol * sizeof(float) * 2;

            // Write tap indices
            memcpy(entry_ptr, indices_ptr + sym * num_taps_per_symbol, num_taps_per_symbol * sizeof(uint16_t));
        }

        // Call the CUDA compute function
        chn_emu_cuda_compute(
            data.data(),
            samples_per_slot,
            samples_per_frame,
            samples_first_symbol,
            samples_other_symbols,
            data_offset,
            "rx",  // direction
            packed_cir.data()
        );
    }, "Apply channel emulation to IQ samples");
}

#endif
