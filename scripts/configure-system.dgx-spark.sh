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

# install git, docker and a few build dependencies
sudo apt update
sudo apt dist-upgrade -y
sudo apt install -y apt-utils coreutils git-core git git-lfs cmake build-essential bc libssl-dev python3 python3-pip python3-venv ninja-build ca-certificates curl pandoc

# Add Docker's official repository
if [ ! -f /etc/apt/keyrings/docker.asc ]; then
  # Add Docker's official GPG key:
  sudo install -m 0755 -d /etc/apt/keyrings
  sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  sudo chmod a+r /etc/apt/keyrings/docker.asc

  # Add the repository to Apt sources:
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
else
  echo "Docker's official GPG key already exists. Skipping..."
fi

# install docker and its plugins
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin nvidia-container-toolkit

# add user to docker group
if [ -z "${USER:-}" ]; then
  echo "Warning: USER is not set. Skipping docker group configuration. You may need to add yourself to the docker group manually."
elif id -nG "$USER" | grep -qw "docker"; then
  echo "User $USER is already in the 'docker' group. Skipping..."
else
  # add user to docker group
  sudo usermod -aG docker $USER  # Log out and back in after this
  echo "User $USER has been added to the 'docker' group. Log out and back in to take effect."
fi

# in spark we need to configure the docker runtime
sudo nvidia-ctk runtime configure --runtime=docker
# docker daemon will be restarted in the next step

# Newer versions of docker require an extra daemon setting. Use a separate
# drop-in to keep existing Docker overrides intact.
dropin_dir=/etc/systemd/system/docker.service.d
sudo mkdir -p "$dropin_dir"
if grep -Fqs 'DOCKER_INSECURE_NO_IPTABLES_RAW=1' "$dropin_dir"/*.conf; then
  echo "Docker already has DOCKER_INSECURE_NO_IPTABLES_RAW=1. Skipping..."
else
  printf '%s\n' '[Service]' 'Environment="DOCKER_INSECURE_NO_IPTABLES_RAW=1"' |
    sudo tee "$dropin_dir/sionna-rk.conf" >/dev/null
fi

if [ "$CI" == "0" ]; then
  echo "Reloading docker daemon..."
  sudo systemctl daemon-reload
  sudo systemctl restart docker
fi

# install tensorrt
sudo apt install -y cuda-toolkit tensorrt nvtop

# add trtexec alias
touch ~/.bash_aliases
if grep -q "alias trtexec=/usr/src/tensorrt/bin/trtexec" ~/.bash_aliases; then
  echo "trtexec alias already exists. Skipping..."
else
  echo 'alias trtexec=/usr/src/tensorrt/bin/trtexec' >> ~/.bash_aliases
fi

# The channel emulator's ZMQ tests compile OAI headers that require SIMDe.
sudo apt install -y libzmq5 libczmq-dev libcjson1 libcjson-dev libsimde-dev

# install python requirements for tutorials
base_dir=$(realpath $(dirname "${BASH_SOURCE[0]}")/../)
pushd $base_dir
python3 -m venv env
source "${base_dir}/env/bin/activate"
python -m pip install -r "${base_dir}/requirements.txt"
# the TensorRT v11 plan builds need ModelOpt; fail here, not at the first plugin build
if ! python -c "import modelopt.onnx.autocast"; then
  echo "ERROR: ModelOpt is not importable in ${base_dir}/env. Install it with:"
  echo "       ${base_dir}/env/bin/python -m pip install -r ${base_dir}/requirements.txt"
  exit 1
fi
deactivate

# install USRP drivers
${base_dir}/scripts/install-usrp.sh $usrp_opt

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
