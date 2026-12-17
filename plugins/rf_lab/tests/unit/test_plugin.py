#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Builds and runs test_plugin.c: the gNB side of the hot-swap.

The test itself is in C, as it drives chest_hotswap.c directly (C estimator
callbacks, int16 buffers, the follower thread). This wrapper lets pytest,
the test runner of all plugins, build and run it.
"""
import subprocess
from pathlib import Path

from conftest import CFLAGS, PLUGIN, gcc


def test_plugin_follows_the_active_file(tmp_path):
    hotswap = tmp_path / "hotswap"
    hotswap.mkdir()
    gcc(*CFLAGS, "-o", tmp_path / "ls.so", PLUGIN / "estimators/ls.c")
    gcc("-Wall", "-Werror", "-g", "-o", tmp_path / "test_plugin", Path(__file__).with_suffix(".c"), PLUGIN / "src/chest_hotswap.c", "-lm", "-lpthread", "-ldl")
    done = subprocess.run([tmp_path / "test_plugin", hotswap, tmp_path / "ls.so"], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and done.stdout.strip().endswith("ok"), done.stdout + done.stderr
