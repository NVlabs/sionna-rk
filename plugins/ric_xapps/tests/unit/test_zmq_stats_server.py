# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("setting, expected", [(None, 500), ("100", 100)])
def test_report_cadence(monkeypatch, setting, expected):
    if setting is None:
        monkeypatch.delenv("SRK_MAC_REPORT_EVERY", raising=False)
    else:
        monkeypatch.setenv("SRK_MAC_REPORT_EVERY", setting)
    monkeypatch.setitem(sys.modules, "xapp_sdk", SimpleNamespace(mac_cb=object))
    monkeypatch.setitem(sys.modules, "zmq", SimpleNamespace())
    server = runpy.run_path(str(Path(__file__).parents[2] / "src/zmq_stats_server.py"))
    callback = server["MACStatsCallback"]()
    indication = SimpleNamespace(ue_stats=[SimpleNamespace(rnti=1, ul_sched_rb=1)])
    for _ in range(expected - 1):
        callback.handle(indication)
    assert not server["goodput_tracking"]
    callback.handle(indication)
    assert 1 in server["goodput_tracking"]
    assert not server["prb_tracking"][1]["ul_prbs"]
