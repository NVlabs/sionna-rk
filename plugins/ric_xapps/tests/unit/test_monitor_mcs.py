#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
from pathlib import Path
import yaml


PLUGIN_DIR = Path(__file__).parents[2]
SCRIPT = PLUGIN_DIR / "src" / "monitor_mcs.py"


def test_monitor_mcs_is_valid_python():
    compile(SCRIPT.read_text(), str(SCRIPT), "exec")


def test_monitor_tracks_print_timing_per_node_and_reconnects():
    source = SCRIPT.read_text()

    assert "global last_print_time" not in source
    assert "self.last_print_time" in source
    assert "ric.Interval_ms_1000" in source
    assert source.count("ric.conn_e2_nodes()") >= 1
    assert "subscribed_nodes" in source


def test_tutorial_enables_unit_tests():
    manifest = yaml.safe_load((PLUGIN_DIR / "tutorial.yaml").read_text())

    assert manifest["tests"]["unit"]["enabled"] is True
