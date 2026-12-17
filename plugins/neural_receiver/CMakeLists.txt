if (ENABLE_DGX_OPTIMIZATIONS)
    add_compile_definitions(ENABLE_DGX_OPTIMIZATIONS)
endif ()

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(PLUGINS_SRC ${PLUGINS_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src/nr_receiver_load.c PARENT_SCOPE)

find_package(CUDAToolkit REQUIRED)
enable_language(CUDA)

# find TensorRT package
find_path(TensorRT_INCLUDE_DIR NAMES NvInfer.h PATHS ${tensorrt_ROOT} /usr/include /usr/local/TensorRT PATH_SUFFIXES include)
find_library(TensorRT_LIBRARY NAMES nvinfer PATHS ${tensorrt_ROOT} /usr/lib /usr/local/TensorRT PATH_SUFFIXES lib)
find_library(TensorRT_ONNX_LIBRARY NAMES nvonnxparser PATHS ${tensorrt_ROOT} /usr/lib /usr/local/TensorRT PATH_SUFFIXES lib)
if (NOT TensorRT_INCLUDE_DIR OR NOT TensorRT_LIBRARY OR NOT TensorRT_ONNX_LIBRARY)
  message(FATAL_ERROR "TensorRT installation missing ${TensorRT_INCLUDE_DIR} ${TensorRT_LIBRARY} ${TensorRT_ONNX_LIBRARY}")
endif ()

add_library(receiver_neural_rx MODULE
  src/runtime/data_processing.cu
  src/runtime/trt_receiver.cpp
  src/nr_receiver_trt.c
)
set_target_properties(receiver_neural_rx PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(receiver_neural_rx PRIVATE ${TensorRT_INCLUDE_DIR} ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(receiver_neural_rx PRIVATE -ftls-model=global-dynamic -Wno-deprecated-declarations -Wno-error=unused-variable -Wno-error=unused-function -Wno-error=unused-result)
target_link_options(receiver_neural_rx PRIVATE -ftls-model=global-dynamic)
target_link_libraries(receiver_neural_rx PRIVATE ${TensorRT_LIBRARY} CUDA::cudart pthread)

add_dependencies(nr-uesoftmodem receiver_neural_rx)
add_dependencies(nr-softmodem receiver_neural_rx)
add_dependencies(receiver_neural_rx generate_T)

# capture
set(PHY_RECEIVER_CAPTURE_SRC
  src/nr_receiver_capture.c
)

add_library(receiver_capture MODULE ${PHY_RECEIVER_CAPTURE_SRC})
target_include_directories(receiver_capture PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(receiver_capture PRIVATE -Wno-deprecated-declarations -Wno-error=unused-variable -Wno-error=unused-result)
target_link_libraries(receiver_capture PRIVATE CUDA::cudart pthread)

add_dependencies(nr-softmodem receiver_capture)
add_dependencies(nr-uesoftmodem receiver_capture)
add_dependencies(receiver_capture generate_T)
