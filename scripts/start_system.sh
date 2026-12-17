#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

usage() {
    echo "Usage: $0 [rfsim|b200] [--channel-emulation [--gui-config FILE | --no-gui]] [--rf-lab] [--dry-run]"
}
die() { echo "$*" >&2; exit 1; }

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/scripts/demo.sh"
mode=rfsim
channel=0 rf_lab=0 dry_run=0 shared_mps=0
no_gui=${SKIP_GUI:-0}
gui_config=
if (( $# )) && [[ $1 != -* ]]; then mode=$1; shift; fi
while (( $# )); do
    case $1 in
        --channel-emulation) channel=1 ;;
        --rf-lab) rf_lab=1 ;;
        --gui-config)
            shift; gui_config=${1:?Missing GUI configuration}
            # A file, or the name of a preset shipped with the GUI.
            if [[ -e $gui_config ]]; then gui_config=$(realpath "$gui_config"); fi ;;
        --no-gui) no_gui=1 ;;
        --dry-run) dry_run=1 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
env_file="$root/config/$mode/.env"
[[ -f $env_file ]] || die "Missing configuration: $env_file"
if (( ! channel )) && [[ -n $gui_config ]]; then die "--gui-config requires --channel-emulation"; fi
if (( channel )) && [[ $mode != b200 && $mode != rfsim ]]; then die "Select b200 or rfsim for channel emulation."; fi

cd "$root"
# Report inherited settings, e.g. exports left in ~/.profile by older installers.
inherited=$(for key in SRK_PRBS SRK_THREAD_POOL SRK_UE_THREAD_POOL SRK_RADIO_CORES GNB_THREAD_POOL \
                       SRK_GUI_CPUS SRK_RF_LAB_CPUS SRK_USB_CPU SRK_GUI_MPS_PERCENT; do
    if [[ -n ${!key:-} ]]; then echo "Environment: $key=${!key}"; fi
done)
CONFIG_NAME=$mode
source scripts/prb_options.sh
if [[ -f $srk_platform_file ]]; then
    echo "Defaults: config/common/platforms/$SRK_PLATFORM.sh (environment takes precedence)"
fi
if [[ -n $inherited ]]; then echo "$inherited"; fi
if [[ $no_gui == 1 ]]; then
    gui_config=
elif (( channel )) && [[ $mode == b200 ]]; then
    gui_config=${gui_config:-spark_quectel.yaml}
fi
if [[ -n $gui_config ]]; then
    export SRK_MPS_DIR="${XDG_RUNTIME_DIR:-/run/user/$UID}/srk-mps"
    if [[ $mode == b200 && $SRK_PLATFORM == "DGX Spark" && ${SRK_PRBS:-} == 106 ]]; then
        shared_mps=1
        select_b210
        export SRK_UID="$UID" SRK_GID="$(id -g)"
        export SRK_GPU_GROUPS="$(getent group video | cut -d: -f3),$(getent group render | cut -d: -f3)"
        export COMPOSE_FILE="$root/config/common/docker-compose.yaml:$root/config/b200/docker-compose.shared-mps.yaml"
        SRK_GUI_MPS_PERCENT=${SRK_GUI_MPS_PERCENT:-$srk_shared_mps_percent}
    fi
    SRK_GUI_MPS_PERCENT=${SRK_GUI_MPS_PERCENT:-40}
    [[ $SRK_GUI_MPS_PERCENT =~ ^([1-9][0-9]?|100)$ ]] || die "Set SRK_GUI_MPS_PERCENT to 1–100."
fi
compose=(docker compose --project-directory "$root/config/common" --env-file "$env_file")

# Ask Compose to expand the selected .env (including any shell overrides).
# Keep only launch settings; never source a user's .env as shell commands.
settings=$("${compose[@]}" config --environment | grep -E '^(GNB_(CONFIG|IMAGE|TAG|THREAD_POOL|EXTRA_OPTIONS|RF_OPTIONS)|FLEXRIC_TAG|UE_EXTRA_OPTIONS)=')
setting() { awk -v key="$1=" 'index($0,key)==1 {print substr($0,length(key)+1)}' <<< "$settings"; }
options=$(setting GNB_EXTRA_OPTIONS)
pool=$(setting GNB_THREAD_POOL)
radio=$(setting GNB_RF_OPTIONS)
if (( channel )); then
    [[ $options != *--cir-folder* ]] || die "Remove --cir-folder before selecting live channel emulation."
    if [[ $options != *--cir-zmq-num-taps* ]]; then
        options="--cir-zmq-num-taps ${CIR_ZMQ_NUM_TAPS:-48}${options:+ $options}"
    fi
fi
if (( rf_lab )); then
    if [[ $options != *--loader.chest.shlibversion* ]]; then
        options="${options:+$options }--loader.chest.shlibversion _hotswap"
    elif [[ $options != *"--loader.chest.shlibversion _hotswap"* ]]; then
        die "RF Lab requires the _hotswap channel estimator."
    fi
fi
export GNB_EXTRA_OPTIONS="$options"
if [[ $options == *--thread-pool* && -n $pool ]]; then
    die "Conflicting thread pools: use SRK_THREAD_POOL instead of --thread-pool in GNB_EXTRA_OPTIONS."
fi
"${compose[@]}" config -q

gnb_config=$(setting GNB_CONFIG)
if [[ $gnb_config != /* ]]; then gnb_config="$root/config/common/$gnb_config"; fi
echo "Mode: $mode ($SRK_PLATFORM), radio defaults: $(basename "$gnb_config")"
if [[ -f $gnb_config ]]; then
    awk '/^[[:space:]]*(L1_[rt]x_thread_core|ru_thread_core|tp_cores|num_tp_cores)[[:space:]]*=/ {sub(/;.*/, ""); sub(/^[[:space:]]*/, "  "); print}' "$gnb_config"
fi
echo "gNB options: $radio $options $pool"
if [[ $mode == *rfsim* ]]; then echo "Software UE: $(setting UE_EXTRA_OPTIONS)"; fi
if (( rf_lab )); then echo "RF Lab CPUs: ${SRK_RF_LAB_CPUS:-unbound}"; fi
if [[ -n $gui_config ]]; then
    echo "GUI CPUs: ${SRK_GUI_CPUS:-unbound}, config: $gui_config"
fi
if (( shared_mps )); then
    echo "Shared MPS: GUI $SRK_GUI_MPS_PERCENT%, gNB 100%"
    gnb_image=$(setting GNB_IMAGE)
    gnb_tag=$(setting GNB_TAG)
    flexric_tag=$(setting FLEXRIC_TAG)
elif [[ -n $gui_config ]]; then
    echo "GUI-only MPS: $SRK_GUI_MPS_PERCENT%"
fi
if (( dry_run )); then exit 0; fi

run=(systemd-run --user --collect --service-type=exec --same-dir)
prepare_demo
if (( channel )) && [[ $mode == rfsim ]]; then "${compose[@]}" down; fi
up=("${compose[@]}" up -d --wait --wait-timeout 60)
"${up[@]}" mysql oai-amf oai-smf oai-upf oai-ext-dn nearRT-RIC
USER_ID=0 GROUP_ID=0 "${up[@]}" oai-gnb
if [[ $mode == *rfsim* ]]; then "${up[@]}" oai-nr-ue; fi
# Refresh the E2 subscription even when only the gNB was recreated.
"${compose[@]}" up -d --no-deps --force-recreate monitor_xapp
if (( channel )) && [[ $mode == rfsim ]]; then start_sim_traffic; fi
if (( channel )) && [[ $mode == b200 ]]; then echo "Start traffic on the physical UE."; fi
start_demo
