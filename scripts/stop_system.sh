#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
set -e  # Stop script on any error

configs_dir=$(realpath $(dirname "${BASH_SOURCE[0]}")/../config)

echo "Shutting down network"

source "$configs_dir/../scripts/demo.sh"

stop_demo_unit srk-raytracer
stop_demo_unit srk-rflab
cd "${configs_dir}/common"
docker compose down
# The gNB and GUI must disconnect before their shared MPS server exits.
stop_demo_unit srk-shared-mps
