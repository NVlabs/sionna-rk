/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
// Loads the hot-swap plugin with OAI's shared library loader, as the other
// tutorials do: --loader.chest.shlibversion _hotswap selects libchest_hotswap.so.

#include <stdlib.h>

#include "chest_plugin.h"
#include "common/utils/LOG/log.h"
#include "common/utils/load_module_shlib.h"
#include "common/utils/utils.h"

void load_chest_lib(chest_interface_t *interface)
{
    loader_shlibfunc_t functions[] = {{.fname = "chest_init"}, {.fname = "chest_get"}, {.fname = "chest_record"}, {.fname = "chest_estimate"}};
    char libname[] = "chest";
    int ret = load_module_version_shlib(libname, NULL, functions, sizeofArray(functions), NULL);
    AssertFatal(ret >= 0, "Error loading the chest library\n");

    // The hot-swap folder is shared with the MCP server (a volume of the gNB container).
    const char *hotswap_dir = getenv("CHEST_HOTSWAP_DIR");
    ret = ((typeof(chest_init) *)functions[0].fptr)(hotswap_dir ? hotswap_dir : "/opt/oai-gnb/plugins/rf_lab/hotswap");
    AssertFatal(ret == 0, "Error starting the chest library\n");

    interface->get = (typeof(chest_get) *)functions[1].fptr;
    interface->record = (typeof(chest_record) *)functions[2].fptr;
    interface->estimate = (typeof(chest_estimate) *)functions[3].fptr;
}
