#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# LDPC CUDA Plugin - builds libldpc_srk_cuda.so (--loader.ldpc.shlibversion _srk_cuda)
#

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

set(LDPC_SRC_DIR ${PROJECT_SOURCE_DIR}/openair1/PHY/CODING)

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

if (ENABLE_DGX_OPTIMIZATIONS)
    add_compile_definitions(ENABLE_DGX_OPTIMIZATIONS)
endif ()

# OAI's segment coding provides the slot coding interface. Its decoder is compiled
# into this library with LDPC_BATCH_DECODER: the thread pool then only prepares the
# LLRs and all segments of a transport block are decoded with one call to the GPU
# (LDPCdecoder_batch). Without the definition, link ldpc_segment instead, which
# calls LDPCdecoder per segment like for the CPU library libldpc.so.
# The library is libldpc_srk_cuda.so, as OAI's own CUDA library is libldpc_cuda.so.
add_library(ldpc_srk_cuda MODULE
                ${LDPC_SRC_DIR}/nrLDPC_encoder/ldpc_encoder_optim8segmulti.c
                ${LDPC_SRC_DIR}/nrLDPC_coding/nrLDPC_coding_segment/nrLDPC_coding_segment_decoder.c
                src/nr_ldpc_cuda.c
                src/runtime/ldpc_decoder.cu
)
target_include_directories(ldpc_srk_cuda PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(ldpc_srk_cuda PRIVATE -Wno-error=unused-variable -Wno-error=unused-function -Wno-error=unused-result)
target_link_libraries(ldpc_srk_cuda PRIVATE ldpc_segment_common CUDA::cudart)
target_compile_definitions(ldpc_srk_cuda PRIVATE LDPC_BATCH_DECODER)
set_target_properties(ldpc_srk_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
)

add_dependencies(ldpctest ldpc_srk_cuda)
add_dependencies(nr-softmodem ldpc_srk_cuda)
add_dependencies(nr-uesoftmodem ldpc_srk_cuda)
add_dependencies(nr_ulsim ldpc_srk_cuda)
add_dependencies(nr_ulschsim ldpc_srk_cuda)
add_dependencies(nr_dlsim ldpc_srk_cuda)
add_dependencies(nr_dlschsim ldpc_srk_cuda)
add_dependencies(ldpc_srk_cuda generate_T)
