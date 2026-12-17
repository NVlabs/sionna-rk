#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Sionna Research Kit - plugins Build Configuration
#

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

option(ENABLE_CUDA "Enable CUDA package" ON)

if (ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
  # Default GPU targets, override via -DCMAKE_CUDA_ARCHITECTURES=<arch>.
  # Must be set before enable_language(CUDA), which otherwise applies the nvcc default.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
      # Orin (sm_87), DGX Spark (sm_121), Thor (sm_110)
      set(CMAKE_CUDA_ARCHITECTURES 87)
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.9)
        list(APPEND CMAKE_CUDA_ARCHITECTURES 121)
      endif()
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 13.0)
        list(APPEND CMAKE_CUDA_ARCHITECTURES 110)
      endif()
    else()
      # Turing to Blackwell discrete GPUs, plus PTX for newer GPUs
      set(CMAKE_CUDA_ARCHITECTURES 75 80 86 89)
      if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL 12.8)
        list(APPEND CMAKE_CUDA_ARCHITECTURES 120 120-virtual)
      else()
        list(APPEND CMAKE_CUDA_ARCHITECTURES 89-virtual)
      endif()
    endif()
  endif()
  message(STATUS "Plugin CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
  enable_language(CUDA)
endif()

# Base plugin entry points (subdirectories add to this via PARENT_SCOPE)
set(PLUGINS_SRC
    common/src/plugins.c
)

# Add plugin subdirectories
if (ENABLE_CUDA)
  add_subdirectory(neural_demapper)
  add_subdirectory(neural_receiver)
  add_subdirectory(ldpc_srk_cuda)
  add_subdirectory(channel_emulation)
endif ()
add_subdirectory(data_acquisition)
add_subdirectory(rf_lab)
add_subdirectory(link_adaptation)

# data_acquisition and neural_demapper both add the demapper loader (a symlink in data_acquisition)
set(plugins_src_unique "")
foreach(src ${PLUGINS_SRC})
  get_filename_component(src ${src} REALPATH BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
  list(APPEND plugins_src_unique ${src})
endforeach()
list(REMOVE_DUPLICATES plugins_src_unique)
set(PLUGINS_SRC ${plugins_src_unique})

# ASN.1 include paths needed by MAC plugin headers (link_adaptation)
include_directories(${CMAKE_BINARY_DIR}/openair2/RRC/NR/MESSAGES)
include_directories(${CMAKE_BINARY_DIR}/openair2/RRC/LTE/MESSAGES)
include_directories(${CMAKE_BINARY_DIR})

# Build plugins plugin library with all sources
add_library(plugins_plugins STATIC ${PLUGINS_SRC} common/src/mac_plugins.c ${MAC_PLUGINS_SRC})
add_dependencies(plugins_plugins generate_T asn1_nr_rrc_hdrs gen_nr_rrc_hdrs asn1_lte_rrc_hdrs gen_lte_rrc_hdrs)
target_link_libraries(nr-uesoftmodem PUBLIC plugins_plugins)
target_link_libraries(nr-softmodem PUBLIC plugins_plugins)
# the PHY libraries call the plugin hooks, this also links the plugins into the PHY simulators
target_link_libraries(PHY_NR plugins_plugins)
target_link_libraries(PHY_NR_NO_AVX_256 plugins_plugins)
# the gNB MAC calls the link adaptation plugin, e.g. in test_nr_mac_gnb
target_link_libraries(L2_NR PRIVATE plugins_plugins)
