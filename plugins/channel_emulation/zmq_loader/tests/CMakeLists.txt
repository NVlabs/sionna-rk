cmake_minimum_required(VERSION 3.18)

# Support multiple CUDA architectures: Orin (sm_87), Thor (sm_110), DGX Spark (sm_121)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "87;110;121")
endif()

project(cir_zmq_python LANGUAGES C CXX)

include(FetchContent)

find_package(Python 3 COMPONENTS Interpreter Development.Module REQUIRED)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

# Detect the installed nanobind package and import it into CMake
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# Find native libraries, with source fallbacks for developer test environments.
find_package(PkgConfig)
if(PkgConfig_FOUND)
  pkg_check_modules(cjson QUIET libcjson)
  pkg_check_modules(zmq QUIET libzmq)
endif()

if(cjson_FOUND)
  set(CJSON_TARGET ${cjson_LIBRARIES})
  set(CJSON_INCLUDE_DIRS ${cjson_INCLUDE_DIRS})
else()
  set(ENABLE_CJSON_TEST OFF CACHE BOOL "" FORCE)
  set(BUILD_SHARED_AND_STATIC_LIBS OFF CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    cjson
    GIT_REPOSITORY https://github.com/DaveGamble/cJSON.git
    GIT_TAG v1.7.18
  )
  FetchContent_MakeAvailable(cjson)
  set(CJSON_TARGET cjson)
  set(CJSON_INCLUDE_DIRS ${cjson_SOURCE_DIR})
endif()

if(zmq_FOUND)
  set(ZMQ_TARGET ${zmq_LIBRARIES})
  set(ZMQ_INCLUDE_DIRS ${zmq_INCLUDE_DIRS})
else()
  set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(WITH_DOCS OFF CACHE BOOL "" FORCE)
  set(WITH_PERF_TOOL OFF CACHE BOOL "" FORCE)
  set(BUILD_SHARED OFF CACHE BOOL "" FORCE)
  set(BUILD_STATIC ON CACHE BOOL "" FORCE)
  FetchContent_Declare(
    libzmq
    GIT_REPOSITORY https://github.com/zeromq/libzmq.git
    GIT_TAG v4.3.5
  )
  FetchContent_MakeAvailable(libzmq)
  set(ZMQ_TARGET libzmq-static)
  set(ZMQ_INCLUDE_DIRS ${libzmq_SOURCE_DIR}/include)
endif()

# Compile the production path as C in addition to the C++ Python test module.
add_library(cir_zmq_c_check OBJECT compile_cir_zmq_as_c.c)
target_include_directories(cir_zmq_c_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../ext/openairinterface5g
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../ext/openairinterface5g/openair1
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../ext/openairinterface5g/common/utils
    ${CJSON_INCLUDE_DIRS}
    ${ZMQ_INCLUDE_DIRS}
)

# Build the Python module
# Set language to CXX for cir_zmq.c since it contains C++ code when ENABLE_NANOBIND is defined
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/../src/cir_zmq.c PROPERTIES LANGUAGE CXX)

nanobind_add_module(cir_zmq_py
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/cir_zmq.c
)
target_compile_definitions(cir_zmq_py PRIVATE ENABLE_NANOBIND)
target_include_directories(cir_zmq_py PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CJSON_INCLUDE_DIRS}
    ${ZMQ_INCLUDE_DIRS}
)

target_link_libraries(cir_zmq_py PRIVATE ${CJSON_TARGET} ${ZMQ_TARGET})
