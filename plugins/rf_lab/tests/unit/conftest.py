#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Shared helpers: build an estimator and run the check harness on it."""
import json
import subprocess
from pathlib import Path

import pytest

PLUGIN = Path(__file__).resolve().parents[2]
BAD = Path(__file__).parent / "bad"
CFLAGS = ["-O2", "-Wall", "-Werror", "-shared", "-fPIC"]
ASAN = ["-fsanitize=address", "-fno-omit-frame-pointer"]


def gcc(*args):
    subprocess.run(["gcc", *map(str, args)], check=True)


@pytest.fixture(scope="session")
def harness(tmp_path_factory):
    """Returns run(source, mode) -> (exit code, parsed JSON or None)."""
    out = tmp_path_factory.mktemp("check")
    gcc("-O2", "-o", out / "check", PLUGIN / "rflab/check.c", "-lm")
    gcc("-O1", "-g", *ASAN, "-o", out / "check_asan", PLUGIN / "rflab/check.c", "-lm")

    def run(source, mode, timeout=10):
        source = Path(source)
        lib = out / f"{source.stem}.{mode}.so"
        binary = "check_asan" if mode == "output" else "check"
        gcc(*CFLAGS, *(ASAN if mode == "output" else []), "-o", lib, source, "-lm")
        done = subprocess.run([out / binary, lib, mode], capture_output=True, text=True, timeout=timeout)
        try:
            return done.returncode, json.loads(done.stdout)
        except json.JSONDecodeError:
            return done.returncode, None

    return run
