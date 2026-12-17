# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import shlex


def test_thor_installs_simde_for_channel_emulator():
    root = Path(__file__).resolve().parents[4]
    script = (root / "scripts/configure-system.agx-thor.sh").read_text()
    installs = (
        shlex.split(line, comments=True)
        for line in script.replace("\\\n", " ").splitlines()
        if line.lstrip().startswith(("sudo apt install ", "sudo apt-get install "))
    )
    assert any("libsimde-dev" in args for args in installs)
