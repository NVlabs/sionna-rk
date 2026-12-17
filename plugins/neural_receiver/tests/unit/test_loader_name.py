#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from pathlib import Path


PLUGIN_DIR = Path(__file__).resolve().parents[2]


def test_neural_receiver_loader_name_is_consistent():
    cmake = (PLUGIN_DIR / "CMakeLists.txt").read_text()
    integration = (PLUGIN_DIR / "tests/integration/run_integration.sh").read_text()

    assert "add_library(receiver_neural_rx MODULE" in cmake
    assert "add_library(receiver_trt MODULE" not in cmake
    assert "--loader.receiver.shlibversion _neural_rx" in integration
    assert "successfully loaded" not in integration
