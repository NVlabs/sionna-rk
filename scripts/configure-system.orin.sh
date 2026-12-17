#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Common setup for the AGX Orin and Orin Nano Super developer kits.
set -euo pipefail
root=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
source "$root/scripts/orin-jetpack.sh"

configure_docker() {
    local key=/etc/apt/keyrings/docker.asc
    local repo=https://download.docker.com/linux/ubuntu
    local dropin=/etc/systemd/system/docker.service.d
    if [[ ! -s $key ]]; then
        sudo install -m 0755 -d /etc/apt/keyrings
        sudo curl -fsSL "$repo/gpg" -o "$key"
        sudo chmod a+r "$key"
    fi
    if [[ ! -s /etc/apt/sources.list.d/docker.list && ! -s /etc/apt/sources.list.d/docker.sources ]]; then
        echo "deb [arch=arm64 signed-by=$key] $repo jammy stable" |
            sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
    fi
    sudo apt update
    sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
    if [[ $ci == 1 ]]; then
        return
    fi

    sudo apt install -y nvidia-container
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo usermod -aG docker "$(id -un)"
    # Keep unrelated systemd overrides intact on existing installations.
    sudo install -d "$dropin"
    printf '%s\n' '[Service]' 'Environment="DOCKER_INSECURE_NO_IPTABLES_RAW=1"' |
        sudo tee "$dropin/sionna-rk.conf" >/dev/null
    sudo systemctl daemon-reload
    sudo systemctl restart docker
}

configure_power() {
    local policy
    sudo nvpmodel -m "$1"
    # Jetson exposes one frequency policy per CPU cluster.
    for policy in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do
        [[ -e $policy ]] || continue
        echo performance | sudo tee "$policy" >/dev/null
    done
    if [[ -f /etc/default/cpufrequtils ]]; then
        sudo sed -i '/^GOVERNOR=/d' /etc/default/cpufrequtils
    fi
    echo 'GOVERNOR="performance"' | sudo tee -a /etc/default/cpufrequtils >/dev/null
}

profile_default() {
    local name=$1 value=$2
    if ! grep -q "^export $name=" "$HOME/.profile" 2>/dev/null; then
        printf 'export %s="%s"\n' "$name" "$value" >> "$HOME/.profile"
    fi
}

# PRBs and CPU pools come from config/common/platforms/ at launch.
configure_profile() {
    local profile="$HOME/.profile"
    local tools='export PATH="/usr/local/cuda/bin:/usr/src/tensorrt/bin:$PATH"'
    profile_default SRK_PLATFORM "$platform"
    if ! grep -Fxq "$tools" "$profile"; then
        printf '%s\n' "$tools" >> "$profile"
    fi
}

platform=$1
shift
case "$platform" in
    "AGX Orin")        power_mode=0 ;;
    "Orin Nano Super") power_mode=2 ;;
    *) echo "Unsupported Orin platform: $platform" >&2; exit 1 ;;
esac
ci=0
if [[ ${1:-} == --ci ]]; then
    ci=1
elif (( $# )); then
    echo "Unknown option: $1" >&2
    exit 1
fi

prepare_orin_jetpack "$ci"
install_orin_python "$root" "$ci"
configure_docker
"$root/scripts/install-usrp.sh" "$@"

if [[ $ci == 0 ]]; then
    configure_profile
    configure_power "$power_mode"
    echo "Log in again to activate Docker group membership and the Orin settings."
fi
