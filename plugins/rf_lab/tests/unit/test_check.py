#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""The offline check harness accepts the shipped estimators and rejects broken ones."""
import subprocess

import pytest

from conftest import BAD, PLUGIN

SIZES = ["1", "4", "24", "51", "106", "273"]


@pytest.mark.parametrize("name", ["ls", "agentic-wiener"])
def test_shipped_estimator_passes_output_check(harness, name):
    code, report = harness(PLUGIN / f"estimators/{name}.c", "output")
    assert code == 0 and report["ok"], report
    assert sorted(report["nmse_db"], key=int) == SIZES


def test_write_past_the_output_is_rejected(harness):
    code, _ = harness(BAD / "overflow.c", "output")
    assert code != 0


def test_nan_output_is_rejected(harness):
    code, report = harness(BAD / "nan.c", "output")
    assert code == 1 and not report["ok"] and "finite" in report["reason"]


def test_estimator_that_never_returns_hits_the_time_limit(harness):
    with pytest.raises(subprocess.TimeoutExpired):
        harness(BAD / "hang.c", "output", timeout=3)


def test_latency_reports_percentiles_at_the_largest_allocation(harness):
    code, report = harness(PLUGIN / "estimators/ls.c", "latency")
    assert code == 0 and report["n_prb"] == 273
    assert 0 < report["p50_us"] <= report["p99_us"]


def test_agentic_wiener_beats_ls_at_every_size_above_one_prb(harness):
    reports = {name: harness(PLUGIN / f"estimators/{name}.c", "output")[1]["nmse_db"] for name in ("ls", "agentic-wiener")}
    for size in SIZES[1:]:
        assert reports["agentic-wiener"][size] < reports["ls"][size], size
    assert reports["agentic-wiener"]["106"] < reports["ls"]["106"] - 5.0


def test_agentic_wiener_is_within_the_latency_budget_at_the_largest_allocation(harness):
    _, report = harness(PLUGIN / "estimators/agentic-wiener.c", "latency")
    assert report["p99_us"] < 100
