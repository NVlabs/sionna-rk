/*
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
#include "plugins.h"
#include "common/config/config_userapi.h"
#include "common/utils/load_module_shlib.h"
#include "common/utils/utils.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// Plugins have no default library (only lib<name>_<version>.so), so without
// --loader.<name>.shlibversion OAI keeps its own implementation.
static bool plugin_configured(const char *name)
{
    configmodule_interface_t *cfg = config_get_if();
    if (cfg == NULL)
        return true;

    char *shlibversion = NULL;
    char prefix[64];
    snprintf(prefix, sizeof(prefix), LOADER_CONFIG_PREFIX ".%s", name);
    paramdef_t params[] = {
        {"shlibversion", NULL, 0, .strptr = &shlibversion, .defstrval = "", TYPE_STRING, 0, NULL},
    };
    config_get(cfg, params, sizeofArray(params), prefix);

    if (shlibversion == NULL || shlibversion[0] == '\0') {
        printf("%s plugin disabled (--loader.%s.shlibversion not set)\n", name, name);
        return false;
    }
    return true;
}

// START marker-plugins
// global entry points for the tutorial plugins
// any global structures defined here.

demapper_interface_t demapper_interface = {0};
receiver_interface_t receiver_interface = {0};
chn_emu_interface_t chn_emu_interface = {0};
cir_file_interface_t cir_file_interface = {0};
cir_zmq_interface_t cir_zmq_interface = {0};
chest_interface_t chest_interface = {0};

void init_plugins(const NR_DL_FRAME_PARMS *fp)
{
    // insert your plugin init here.

    if (plugin_configured("demapper"))
        load_demapper_lib(NULL, &demapper_interface);
    if (plugin_configured("receiver"))
        load_receiver_lib(NULL, &receiver_interface);
    init_channel_emulator_libs(fp);

    if (plugin_configured("chest"))
        load_chest_lib(&chest_interface);
}

void free_plugins()
{
    // insert your plugin release/free here.

    if (demapper_interface.shutdown)
        free_demapper_lib(&demapper_interface);
    free_receiver_lib(&receiver_interface);
    free_channel_emulator_libs();
}

void worker_thread_plugin_init()
{
    // insert your plugin per thread initialization here.

    if (demapper_interface.init_thread)
        demapper_interface.init_thread();

    if (receiver_interface.init_thread)
        receiver_interface.init_thread();

    if (is_channel_emulation_enabled())
        init_channel_emulator_worker_thread();
}

// END marker-plugins
