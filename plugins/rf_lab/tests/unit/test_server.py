#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""The testbed operations behind the MCP tools, without a gNB: the hot-swap
folder is a temp dir and the stats stream is replaced."""
import json
import sys
import threading
import time

import pytest

from conftest import BAD, PLUGIN

sys.path.insert(0, str(PLUGIN / "rflab"))
import server  # noqa: E402

LS = (PLUGIN / "estimators/ls.c").read_text()
GOOD = {"ul_mbps": 20.0, "bler": 0.1, "mcs": 20.0}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A server on an empty hot-swap folder with steady uplink and a short scene."""
    monkeypatch.setattr(server, "HOTSWAP_DIR", tmp_path)
    monkeypatch.setattr(server, "read_stats", lambda seconds: dict(GOOD))
    monkeypatch.setattr(server, "scene_seconds", lambda: 0.2)
    monkeypatch.setattr(server, "WATCHDOG_S", 0.3)
    monkeypatch.setattr(server, "STATUS_MAX_AGE_S", 1e9)  # no gNB here that keeps status.json fresh

    # A stand-in for the gNB: it follows `active` at once and reports it in status.json.
    real_swap = server.swap

    def swap_and_follow(name):
        real_swap(name)
        (tmp_path / "status.json").write_text(json.dumps({"active": name, "calls": 100, "p50_us": 1.0, "p99_us": 2.0, "error": ""}))

    monkeypatch.setattr(server, "swap", swap_and_follow)
    swap_and_follow("default")
    assert server.submit_estimator("ls", LS)["passed"]
    return server


def active(lab):
    path = lab.HOTSWAP_DIR / "active"
    return path.read_text().strip() if path.exists() else ""


def test_template_is_the_ls_estimator_with_its_contract():
    assert server.get_template() == LS and "6 * n_prb" in LS


def test_submit_reports_every_check(lab):
    report = lab.submit_estimator("ls2", LS)
    assert report["passed"]
    assert all(report["checks"][c]["ok"] for c in ("name", "build", "symbols", "output", "latency"))
    assert report["checks"]["latency"]["p99_us"] > 0


def test_submit_rejects_a_taken_or_malformed_name(lab):
    assert "exists" in lab.submit_estimator("ls", LS + "// changed\n")["error"]
    assert "name" in lab.submit_estimator("Bad Name", LS)["error"]
    assert "name" in lab.submit_estimator("default", LS)["error"]


@pytest.mark.parametrize(
    "name, code, failed",
    [
        ("heap", (BAD / "malloc.c").read_text(), "symbols"),
        ("files", '#include <stdio.h>\n' + LS.replace("const int n_pilots", 'FILE *f = fopen("/tmp/x", "w");\n    if (f)\n        fclose(f);\n    const int n_pilots'), "symbols"),
        ("warning", LS.replace("const int n_pilots", "int unused;\n    const int n_pilots"), "build"),
        ("overflow", (BAD / "overflow.c").read_text(), "output"),
        ("nan", (BAD / "nan.c").read_text(), "output"),
        ("weak", "extern int usleep(unsigned) __attribute__((weak));\n" + LS.replace("const int n_pilots", "if (usleep)\n        usleep(1);\n    const int n_pilots"), "symbols"),
        ("state", LS.replace("const int n_pilots", "static float last;\n    h[0] = last;\n    last = z[0];\n    const int n_pilots"), "symbols"),
        ("small-buffer", LS.replace("const int n_pilots", "float copy[2 * 6 * 106] = {0};\n    for (int i = 0; i < 12 * n_prb; i++)\n        copy[i] = z[i];\n    h[0] = copy[0];\n    const int n_pilots"), "output"),
        ("zero-input", LS.replace("const int n_pilots", "h[0] = z[0] / z[0];\n    const int n_pilots").replace("h[4 * m] = z[2 * m];", "h[4 * m] = z[2 * m] + (m ? 0 : h[0] - 1);"), "output"),
    ],
    ids=["heap", "files", "warning", "overflow", "nan", "weak", "state", "small-buffer", "zero-input"],
)
def test_submit_fails_the_right_check(lab, name, code, failed):
    report = lab.submit_estimator(name, code)
    assert not report["passed"] and not report["checks"][failed]["ok"], report
    assert report["reason"].startswith(f"{failed}: ") and report["reason"] != f"{failed}: failed", report
    assert "not passed" in lab.activate_estimator(name)["error"]


def test_a_passed_estimator_has_no_reason(lab):
    assert "reason" not in lab.submit_estimator("ls2", LS)


def test_build_failure_names_the_compiler_error(lab):
    report = lab.submit_estimator("typo", LS.replace("const int n_pilots", "const int n_pilots = undeclared;\n    const int n_pilots2"))
    assert report["reason"].startswith("build: ") and "undeclared" in report["reason"]


def test_build_failure_of_the_sanitizer_build_keeps_its_log(lab, monkeypatch):
    monkeypatch.setattr(lab, "ASAN", ["-fsanitize=no-such-sanitizer"])
    report = lab.submit_estimator("asan", LS)
    assert not report["checks"]["build"]["ok"] and "no-such-sanitizer" in report["checks"]["build"]["log"]


def test_missing_export_is_explained(lab):
    report = lab.submit_estimator("renamed", LS.replace("void channel_estimator(", "void estimator("))
    assert report["reason"] == "symbols: does not export the function channel_estimator"


def test_a_failed_name_can_be_submitted_again_but_a_passed_one_cannot(lab):
    assert not lab.submit_estimator("retry", LS.replace("const int n_pilots", "int unused;\n    const int n_pilots"))["passed"]
    assert lab.submit_estimator("retry", LS)["passed"]
    assert "exists" in lab.submit_estimator("retry", LS + "// changed\n")["error"]


def test_submitting_the_code_of_a_passed_estimator_again_returns_its_report(lab):
    report = lab.submit_estimator("again", LS)
    assert lab.submit_estimator("again", LS) == report


def test_estimator_that_never_returns_fails_within_the_time_limit(lab, monkeypatch):
    monkeypatch.setattr(lab, "CHECK_TIMEOUT_S", 2)
    start = time.time()
    report = lab.submit_estimator("hang", (BAD / "hang.c").read_text())
    assert not report["passed"] and "time limit" in report["checks"]["output"]["reason"]
    assert time.time() - start < 15


def test_activate_puts_a_uniquely_named_library_into_the_hot_swap_bin(lab):
    result = lab.activate_estimator("ls")
    assert result == {"active": "ls", "watchdog": "passed"}
    assert active(lab).startswith("ls.") and (lab.HOTSWAP_DIR / active(lab)).exists()
    assert lab.list_estimators()["active"] == "ls"
    assert lab.activate_estimator("default")["active"] == "default" and active(lab) == ""


def test_activate_unknown_estimator_changes_nothing(lab):
    lab.activate_estimator("ls")
    before = active(lab)
    assert "unknown" in lab.activate_estimator("nope")["error"] and active(lab) == before


def test_watchdog_rolls_back_when_bler_jumps(lab, monkeypatch):
    stats = iter([dict(GOOD)] + [dict(GOOD, bler=0.9)] * 100)
    monkeypatch.setattr(lab, "read_stats", lambda seconds: next(stats))
    result = lab.activate_estimator("ls")
    assert result["watchdog"].startswith("rolled back") and "BLER" in result["watchdog"]
    assert result["active"] == "default" and active(lab) == ""


def test_watchdog_rolls_back_when_live_latency_exceeds_the_budget(lab, monkeypatch):
    slow = {"active": "ls", "calls": 5000, "p50_us": 10, "p99_us": 10 * lab.LATENCY_BUDGET_US, "error": ""}
    monkeypatch.setattr(lab, "gnb_status", lambda: slow)
    result = lab.activate_estimator("ls")
    assert result["watchdog"].startswith("rolled back") and "latency" in result["watchdog"]
    assert active(lab) == ""


def test_watchdog_rolls_back_when_the_gnb_cannot_load_the_library(lab, monkeypatch):
    monkeypatch.setattr(lab, "gnb_status", lambda: {"active": "default", "calls": 0, "p50_us": 0, "p99_us": 0, "error": "cannot load"})
    assert "cannot load" in lab.activate_estimator("ls")["watchdog"] and active(lab) == ""


def test_watchdog_rolls_back_when_the_gnb_never_ran_the_estimator(lab, monkeypatch):
    # e.g. a UE configuration the hook does not cover: the gNB keeps reporting another estimator
    monkeypatch.setattr(lab, "gnb_status", lambda: {"active": "default", "calls": 100, "p50_us": 1, "p99_us": 2, "error": ""})
    result = lab.activate_estimator("ls")
    assert result["watchdog"].startswith("rolled back") and "did not run" in result["watchdog"] and active(lab) == ""


def test_watchdog_rolls_back_when_the_uplink_dies_after_the_swap(lab, monkeypatch):
    calls = []

    def stats(seconds):
        calls.append(seconds)
        if len(calls) > 1:
            raise RuntimeError("no uplink traffic")
        return dict(GOOD)

    monkeypatch.setattr(lab, "read_stats", stats)
    result = lab.activate_estimator("ls")
    assert result["watchdog"].startswith("rolled back") and "no uplink" in result["watchdog"]
    assert result["active"] == "default" and active(lab) == ""


def test_default_also_gets_the_settle_time(lab, monkeypatch):
    monkeypatch.setattr(lab, "WATCHDOG_S", 1.0)
    monkeypatch.setattr(lab, "read_stats", lambda seconds: time.sleep(0.2) or dict(GOOD))
    start = time.time()
    assert lab.activate_estimator("default")["watchdog"] == "passed"
    assert time.time() - start >= 1.0


def test_activate_refuses_without_uplink(lab, monkeypatch):
    def no_uplink(seconds):
        raise RuntimeError("no uplink traffic")

    monkeypatch.setattr(lab, "read_stats", no_uplink)
    assert "no uplink" in lab.activate_estimator("ls")["error"] and active(lab) == ""


def test_evaluate_measures_one_scene_and_restores_the_previous_estimator(lab):
    lab.submit_estimator("other", LS)
    lab.activate_estimator("other")
    result = lab.evaluate_estimator("ls")
    assert result["name"] == "ls" and result["seconds"] == 0.2
    assert result["ul_mbps"] == 20.0 and result["bler"] == 0.1 and result["mcs"] == 20.0
    assert {"live_p50_us", "live_p99_us"} <= set(result)
    assert active(lab).startswith("other.")


def test_evaluate_restores_the_previous_estimator_when_the_measurement_fails(lab, monkeypatch):
    calls = []

    def stats(seconds):
        calls.append(seconds)
        if seconds == 0.2:  # the scene measurement itself
            raise RuntimeError("stats stream lost")
        return dict(GOOD)

    monkeypatch.setattr(lab, "read_stats", stats)
    assert "stats stream lost" in lab.evaluate_estimator("ls")["error"]
    assert active(lab) == ""


def test_second_live_change_fails_at_once_with_busy(lab, monkeypatch):
    monkeypatch.setattr(lab, "scene_seconds", lambda: 1.0)
    monkeypatch.setattr(lab, "read_stats", lambda seconds: time.sleep(min(seconds, 1.0)) or dict(GOOD))
    first = {}
    thread = threading.Thread(target=lambda: first.update(lab.evaluate_estimator("ls")))
    thread.start()
    time.sleep(0.3)
    start = time.time()
    second = lab.activate_estimator("default")
    assert second["error"].startswith("busy: evaluate ls") and time.time() - start < 0.2
    assert lab.list_estimators()["busy"] == "evaluate ls"
    thread.join()
    assert first["name"] == "ls" and active(lab) == "" and lab.list_estimators()["busy"] is None


def test_scene_length_comes_from_the_cir_folder(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"channel_emulation": {"num_taps": 1, "num_cirs": 14 * 2000 * 60}}))
    monkeypatch.setattr(server, "CIR_FOLDER", tmp_path)
    monkeypatch.setattr(server, "SLOT_S", 0.0005)
    assert server.scene_seconds() == pytest.approx(60)


def test_read_stats_gives_up_when_the_stream_reports_no_ue(monkeypatch):
    import zmq

    publisher = zmq.Context.instance().socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    stop = threading.Event()

    def publish():
        while not stop.is_set():
            publisher.send_multipart([b"ue_stats", json.dumps({"UE_stats": []}).encode()])
            time.sleep(0.05)

    thread = threading.Thread(target=publish)
    thread.start()
    monkeypatch.setattr(server, "STATS_ADDR", f"tcp://127.0.0.1:{port}")
    try:
        start = time.time()
        with pytest.raises(RuntimeError, match="no UE"):
            server.read_stats(0.5)
        assert time.time() - start < 6
    finally:
        stop.set()
        thread.join()
        publisher.close(linger=0)


def test_activating_again_never_rewrites_a_library_the_gnb_has_loaded(lab):
    lab.activate_estimator("ls")
    library = lab.HOTSWAP_DIR / active(lab)
    before = (library.stat().st_ino, library.stat().st_mtime_ns)
    lab.activate_estimator("default")
    lab.activate_estimator("ls")
    assert (library.stat().st_ino, library.stat().st_mtime_ns) == before


def test_a_gnb_that_stopped_updating_its_status_is_reported(lab, monkeypatch):
    monkeypatch.setattr(lab, "STATUS_MAX_AGE_S", 0.0)
    assert "status.json" in lab.list_estimators()["live"]["error"]
    result = lab.activate_estimator("ls")
    assert result["watchdog"].startswith("rolled back") and "status.json" in result["watchdog"]
    assert "status.json" in lab.evaluate_estimator("ls")["error"] and active(lab) == ""


def test_missing_status_file_is_reported(lab):
    (lab.HOTSWAP_DIR / "status.json").unlink()
    assert "status.json" in lab.gnb_status()["error"]


def test_read_stats_follows_the_ue_that_sends_uplink(monkeypatch):
    import zmq

    publisher = zmq.Context.instance().socket(zmq.PUB)
    port = publisher.bind_to_random_port("tcp://127.0.0.1")
    stop = threading.Event()
    stale = {"rnti": 1, "goodput_up": 0.0, "bler_up": 0.0, "mcs_up": 0}  # a UE that re-attached leaves its old entry behind
    live = {"rnti": 2, "goodput_up": 12.0, "bler_up": 0.1, "mcs_up": 15}

    def publish():
        while not stop.is_set():
            publisher.send_multipart([b"ue_stats", json.dumps({"UE_stats": [stale, live]}).encode()])
            time.sleep(0.05)

    thread = threading.Thread(target=publish)
    thread.start()
    monkeypatch.setattr(server, "STATS_ADDR", f"tcp://127.0.0.1:{port}")
    try:
        assert server.read_stats(0.5) == {"ul_mbps": 12.0, "bler": 0.1, "mcs": 15.0}
    finally:
        stop.set()
        thread.join()
        publisher.close(linger=0)
