#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

# The gNB only contains the loader. The hot-swap itself is a library that the
# gNB loads with --loader.chest.shlibversion _hotswap; the estimators it swaps
# are built at runtime by the MCP server (rflab/server.py).
set(PLUGINS_SRC ${PLUGINS_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/src/chest_load.c PARENT_SCOPE)

add_library(chest_hotswap MODULE src/chest_hotswap.c)
target_link_libraries(chest_hotswap PRIVATE m pthread dl)
add_dependencies(nr-softmodem chest_hotswap)
