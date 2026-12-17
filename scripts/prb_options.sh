#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Platform and bandwidth defaults for the Compose .env files, sourced before
# starting services. Set CONFIG_NAME (e.g. b200) before sourcing.

srk_scripts=$(dirname "${BASH_SOURCE[0]}")
if [[ -z ${SRK_PLATFORM:-} ]]; then SRK_PLATFORM=$("$srk_scripts/detect_host.sh" || true); fi
export SRK_PLATFORM  # Compose selects the platform-specific radio runtime file.

# PRBs and CPU assignments are set once per platform.
srk_platform_file="$srk_scripts/../config/common/platforms/$SRK_PLATFORM.sh"
if [[ -f $srk_platform_file ]]; then source "$srk_platform_file"; fi

case "${SRK_PRBS:-}" in
    24)  export SRK_UE_SSB=24 ;;
    51)  export SRK_UE_SSB=186 ;;
    106) export SRK_UE_SSB=516 SRK_USRP_SAMPLING="${SRK_USRP_SAMPLING--E}" ;;
    "")  ;;
    *)   echo "Error: unsupported SRK_PRBS=${SRK_PRBS} (use 24, 51 or 106)"; exit 1 ;;
esac

# With a USRP, apply the platform's RU worker count at every bandwidth unless
# the user supplies a custom gNB configuration or radio core layout.
export SRK_RADIO_CORES="${SRK_RADIO_CORES:-}"
if [[ ${CONFIG_NAME:-} == b200 && -n ${srk_ru_workers:-} && -z ${GNB_CONFIG:-} && -z $SRK_RADIO_CORES ]]; then
    export SRK_RADIO_CORES="--RUs.[0].num_tp_cores $srk_ru_workers"
fi
