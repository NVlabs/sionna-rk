#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared by the AGX Orin and Orin Nano installers. Never upgrade the BSP or
# mix Jetson APT branches implicitly, especially on a custom kernel.
check_orin_compute() {
    local trt
    trt=$(dpkg-query -W -f='${Version}' libnvinfer10 2>/dev/null || true)
    if [[ $trt != 10.3.* || ! -x /usr/src/tensorrt/bin/trtexec ]] ||
       ! /usr/local/cuda/bin/nvcc --version 2>/dev/null | grep -q 'release 12\.6,'; then
        echo "Orin requires CUDA 12.6 and TensorRT 10.3 development tools. See doc/source/setup/jetson_orin.rst." >&2
        return 1
    fi
}

prepare_orin_jetpack() {
    local ci=$1 bsp=container
    if [[ $ci == 0 ]]; then
        bsp=$(dpkg-query -W -f='${Version}' nvidia-l4t-core 2>/dev/null || true)
    fi
    case "${bsp%%-*}" in
        36.4.*)
            sudo apt update
            sudo apt install -y cuda-toolkit-12-6 libcudnn9-cuda-12 nvidia-l4t-dla-compiler \
                'tensorrt=10.3.*' 'python3-libnvinfer=10.3.*'
            check_orin_compute || return 1
            ;;
        36.3.*)
            # NVIDIA supports a separately installed R36.4 compute stack here.
            # Do not run dist-upgrade or install BSP packages from R36.4.
            check_orin_compute || return 1
            sudo apt update
            ;;
        container)
            # CI exercises package installation, not the board's compute stack.
            sudo apt update
            ;;
        *)
            echo "Expected JetPack 6.2.1 (L4T R36.4.4) on Orin; found ${bsp:-no L4T package}." >&2
            return 1
            ;;
    esac
    sudo apt install -y apt-utils coreutils git-core git git-lfs cmake build-essential bc libssl-dev \
        python3 python3-dev python3-pip python3-venv python3-yaml ninja-build ca-certificates curl wget pandoc \
        libopenblas-dev libsimde-dev cpufrequtils pkg-config libzmq5 libzmq3-dev libczmq-dev libcjson1 libcjson-dev
}

install_orin_python() (
    set -e
    # The venv needs system site packages for TensorRT, which also exposes
    # ~/.local; pip would then skip packages installed there with --user.
    export PYTHONNOUSERSITE=1
    local root=$1 ci=$2
    local venv=${VIRTUAL_ENV:-"$root/env"}
    if [[ ! -f "$venv/pyvenv.cfg" ]]; then
        /usr/bin/python3 -m venv --system-site-packages "$venv"
    fi
    local python="$venv/bin/python"
    "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))' || {
        echo "JetPack 6 requires a Python 3.10 virtual environment: $venv" >&2
        return 1
    }
    "$python" -m pip install -r "$root/requirements_orin.txt"
    # NVIDIA's Jetson wheel searches torch/lib, not the cuSPARSELt wheel's
    # directory. Keep the link local to the installation, not in /usr/lib.
    "$python" - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import os

lib = "libcusparseLt.so.0"
package = distribution("nvidia-cusparselt-cu12")
source = next(f.locate() for f in package.files if f.name == lib)
target = Path(distribution("torch").locate_file("torch/lib")) / lib
if not target.exists():
    target.symlink_to(os.path.relpath(source, target.parent))
PY
    # JetPack 6 ships Python 3.10; do not let Sionna replace the Jetson wheel.
    "$python" -m pip install --no-deps --ignore-requires-python "sionna-no-rt==2.2.1"
    if [[ $ci == 0 ]]; then
        "$python" -c 'import tensorrt as trt, sys; sys.exit(not trt.__version__.startswith("10.3."))' || {
            echo "TensorRT 10.3 bindings missing. Use a Python 3.10 venv with --system-site-packages." >&2
            return 1
        }
        "$python" -c 'import numpy as np, torch; torch.from_numpy(np.zeros(1)).cuda().cpu().numpy()' || {
            echo "CUDA PyTorch/NumPy check failed. See doc/source/setup/sionna.rst." >&2
            return 1
        }
    fi
    echo "To use this environment: source \"$venv/bin/activate\""
)
