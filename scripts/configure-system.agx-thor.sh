#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

set -euo pipefail

# --ci skips host-only steps that are not available in CI containers
CI=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --ci) CI=1 ;;
    esac
    shift
done
usrp_opt=""
if [ "$CI" == "1" ]; then
  usrp_opt="--ci"
fi

echo "This script requires elevated privileges."
echo "It will ask for password on the first call to sudo."

base_dir=$(realpath "$(dirname "${BASH_SOURCE[0]}")/..")
# JetPack 7.2.2 (L4T 39.2.2). NVIDIA ships this TensorRT build with CUDA 13.2.2.
THOR_TRT_VERSION=11.4.1.31-1+cuda13.4
THOR_CUDA_TOOLKIT_VERSION=13.2.2-1
# The generic CUDA CI image has no Jetson Linux packages.
l4t=""
if [[ $CI == 0 ]]; then
  l4t=$(dpkg-query -W -f='${Version}' nvidia-l4t-core)
fi

# Leave distribution and JetPack upgrades to the system administrator.
sudo apt update
sudo apt install -y apt-utils coreutils git-core git git-lfs cmake build-essential bc libssl-dev python3 python3-pip python3-venv python3-yaml ninja-build ca-certificates curl gpg pandoc cpufrequtils

if [ ! -f /etc/apt/keyrings/docker.asc ]; then
  # Add Docker's official GPG key:
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc
fi

if [ ! -f /etc/apt/sources.list.d/docker.list ]; then
  # Add the repository to Apt sources:
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
fi

# R39.2 ships its own compatible Container Toolkit. Adding the upstream
# repository there can displace the version required by nvidia-container.
if [[ $CI == 1 || $l4t == 38.* ]]; then
  if [ ! -f /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg ]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
      sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  fi
  if [ ! -s /etc/apt/sources.list.d/nvidia-container-toolkit.list ]; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
      sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
  fi
fi

sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo apt install -y --no-remove --no-upgrade \
  libnvidia-container-tools libnvidia-container1 nvidia-container-toolkit nvidia-container-toolkit-base
if [[ $l4t == 39.2.* ]]; then
  sudo apt install -y --no-remove "cuda-toolkit-13-2=$THOR_CUDA_TOOLKIT_VERSION" \
    "tensorrt=$THOR_TRT_VERSION" "python3-libnvinfer=$THOR_TRT_VERSION"
else
  # Never switch the host's L4T repository or install R39 packages on R38.
  sudo apt install -y --no-upgrade cuda-toolkit tensorrt python3-libnvinfer
fi

# Do not source an interactive .bashrc under set -u or expand the current
# shell's library path into a persistent setting.
if ! command -v nvcc >/dev/null; then
  for setting in 'export PATH=/usr/local/cuda/bin:$PATH' \
                 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}'; do
    grep -Fxqs "$setting" ~/.bashrc || echo "$setting" >> ~/.bashrc
  done
  export PATH="/usr/local/cuda/bin:$PATH"
  export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

if [ -z "${USER:-}" ]; then
  echo "Warning: USER is not set. Skipping docker group configuration. You may need to add yourself to the docker group manually."
elif id -nG "$USER" | grep -qw "docker"; then
  echo "User $USER is already in the 'docker' group. Skipping..."
else
  # add user to docker group
  sudo usermod -aG docker "$USER"  # Log out and back in after this
  echo "User $USER has been added to the 'docker' group. Log out and back in to take effect."
fi

# we need to configure the docker runtime
sudo nvidia-ctk runtime configure --runtime=docker
# docker daemon will be restarted in the next step

# Keep local Docker overrides intact, including settings from earlier installs.
dropin_dir=/etc/systemd/system/docker.service.d
sudo mkdir -p "$dropin_dir"
if ! grep -Fqs 'DOCKER_INSECURE_NO_IPTABLES_RAW=1' "$dropin_dir"/*.conf; then
  sudo tee -a "$dropin_dir/90-sionna-rk.conf" <<EOF

[Service]
Environment="DOCKER_INSECURE_NO_IPTABLES_RAW=1"
EOF
fi

if [ "$CI" == "0" ]; then
  echo "Reloading docker daemon..."
  sudo systemctl daemon-reload
  sudo systemctl restart docker
fi

# TensorRT 11 installs /usr/bin/trtexec. Only older packages need the alias.
if ! command -v trtexec >/dev/null && [[ -x /usr/src/tensorrt/bin/trtexec ]] &&
   ! grep -Fqs "alias trtexec=" ~/.bash_aliases; then
  echo 'alias trtexec=/usr/src/tensorrt/bin/trtexec' >> ~/.bash_aliases
fi

# The channel emulator's ZMQ tests compile OAI headers that require SIMDe.
sudo apt install -y libzmq5 libczmq-dev libcjson1 libcjson-dev libsimde-dev

# install Python requirements for tutorials; TensorRT remains system-provided
python3 -m venv "${base_dir}/env"
source "${base_dir}/env/bin/activate"
# Expose JetPack's Python bindings in this venv, including non-login shells.
site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo /usr/lib/python3.12/dist-packages > "$site_packages/jetpack-tensorrt.pth"
python -m pip install -r "${base_dir}/requirements_thor.txt"
if ! python_trt=$(python -c 'import tensorrt; print(tensorrt.__version__)'); then
  echo "ERROR: Cannot import TensorRT in ${base_dir}/env. Check python3-libnvinfer." >&2
  exit 1
fi
echo "TensorRT $python_trt"
if [[ $l4t == 39.2.* && $python_trt != "${THOR_TRT_VERSION%%-*}" ]]; then
  echo "ERROR: Expected JetPack TensorRT ${THOR_TRT_VERSION%%-*}, found $python_trt in ${base_dir}/env." >&2
  exit 1
fi
# the TensorRT v11 plan builds need ModelOpt; fail here, not at the first plugin build
if ! python -c "import modelopt.onnx.autocast"; then
  echo "ERROR: ModelOpt is not importable in ${base_dir}/env. Install it with:"
  echo "       ${base_dir}/env/bin/python -m pip install -r ${base_dir}/requirements_thor.txt"
  exit 1
fi
deactivate

# install USRP drivers
${base_dir}/scripts/install-usrp.sh $usrp_opt

if [ "$CI" == "0" ]; then
  # Query the current power mode
  sudo nvpmodel -q

  # Set power mode to remove limits
  sudo nvpmodel -m 0

  # Change power mode permanently
  if grep -q "< PM_CONFIG DEFAULT=0 >" /etc/nvpmodel.conf; then
    echo "Power mode already set to max-performance. Skipping..."
  else
    sudo sed -i 's|< PM_CONFIG DEFAULT=1 >|< PM_CONFIG DEFAULT=0 >|' /etc/nvpmodel.conf
  fi

  # Needs to be done for each core group individually
  # Change governor of core pairs
  sudo cpufreq-set -c 0 -g performance
  sudo cpufreq-set -c 2 -g performance
  sudo cpufreq-set -c 4 -g performance
  sudo cpufreq-set -c 6 -g performance
  sudo cpufreq-set -c 8 -g performance
  sudo cpufreq-set -c 10 -g performance
  sudo cpufreq-set -c 12 -g performance
fi

# set governor to performance, persist reboots
if [ -f /etc/default/cpufrequtils ] && grep -q "GOVERNOR=\"performance\"" /etc/default/cpufrequtils; then
  echo "Governor already set to performance. Skipping..."
else
  echo 'GOVERNOR="performance"' | sudo tee /etc/default/cpufrequtils
fi

# configure SRK_PLATFORM variable. Used to decide platform flags
if [ -z "${SRK_PLATFORM:-}" ]; then
  export SRK_PLATFORM=$( ${base_dir}/scripts/detect_host.sh )
  echo "export SRK_PLATFORM=\"$SRK_PLATFORM\"" >> ~/.profile
  echo "SRK_PLATFORM set to $SRK_PLATFORM"
else
  echo "SRK_PLATFORM set to $SRK_PLATFORM, not changed."
fi

echo "Startup reads PRBs and CPU defaults from config/common/platforms/$SRK_PLATFORM.sh."
echo "Existing SRK_* exports take precedence. Check with ./scripts/start_system.sh b200 --dry-run."

if [[ $CI == 0 && $l4t != 39.2.* ]]; then
  echo "WARNING: Jetson Linux $l4t is older than the supported JetPack 7.2.2 (Jetson Linux 39.2.2)."
  echo "WARNING: Its driver reports an older CUDA version than the radio images require, so"
  echo "WARNING: build-oai-images.sh sets NVIDIA_DISABLE_REQUIRE=1 in the images as a workaround."
  echo "WARNING: Upgrading to JetPack 7.2.2 is recommended to remove this workaround."
fi
