#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Agentic RF Lab: the testbed as an MCP server.

An agent (or a notebook, or you) can ask this server to

    get_template        read the channel estimator contract
    submit_estimator    send C code and have it compiled and checked
    list_estimators     see what is registered and what runs in the gNB
    activate_estimator  hot-swap an estimator into the running gNB
    evaluate_estimator  run it for one loop of the emulated scene and
                        get uplink throughput and execution latency back

The gNB side is a plugin (start the gNB with --loader.chest.shlibversion
_hotswap) and two files in the hot-swap folder, which is mounted into the gNB
container: we write the library to load into `active`, the gNB writes what it
runs and how long each call takes into `status.json`.

    python server.py [--host 0.0.0.0] [--port 8000]

This is a blueprint for a lab network: there is no authentication, and
submitted code runs inside the gNB.
"""

import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import zmq

PLUGIN = Path(__file__).resolve().parent.parent
HOTSWAP_DIR = Path(os.environ.get("RFLAB_HOTSWAP_DIR", PLUGIN / "hotswap"))
CIR_FOLDER = Path(os.environ.get("RFLAB_CIR_FOLDER", PLUGIN.parent / "channel_emulation/data/pass_through_cir"))
STATS_ADDR = os.environ.get("RFLAB_STATS_ADDR", "tcp://localhost:5555")

CFLAGS = ["-O2", "-Wall", "-Werror", "-shared", "-fPIC"]
ASAN = ["-fsanitize=address", "-fno-omit-frame-pointer"]
# What an estimator may call: math, and what the compiler itself emits.
ALLOWED_SYMBOLS = set(
    "sin cos tan asin acos atan atan2 sinh cosh tanh exp exp2 log log2 log10 pow sqrt cbrt hypot "
    "fabs floor ceil round trunc fmod fmin fmax copysign".split()
)
ALLOWED_SYMBOLS |= {name + "f" for name in ALLOWED_SYMBOLS} | {"sincos", "sincosf"}
ALLOWED_SYMBOLS |= {"memcpy", "memset", "memmove", "__stack_chk_fail", "__stack_chk_guard"}
ALLOWED_SYMBOLS |= {"__gmon_start__", "__cxa_finalize", "_ITM_registerTMCloneTable", "_ITM_deregisterTMCloneTable"}
# Writable data that every shared library has; anything else is state kept between calls.
TOOLCHAIN_DATA = {"__TMC_END__", "__dso_handle", "completed.0", "__do_global_dtors_aux_fini_array_entry", "__frame_dummy_init_array_entry"}

CHECK_TIMEOUT_S = 20       # time limit of one offline check
LATENCY_BUDGET_US = 100    # p99 of one estimator call, offline and live
WATCHDOG_S = 5             # how long a new estimator is watched; also lets the MCS settle
WATCHDOG_BLER_MARGIN = 0.3 # allowed rise of the uplink BLER during that time
STATUS_MAX_AGE_S = 3       # the gNB writes status.json once per second
SLOT_S = 0.0005            # slot duration at 30 kHz subcarrier spacing

_live = threading.Lock()   # one live change (activate, evaluate) at a time
_busy = None


def run(command, timeout=60):
    """Run a command; returns (ok, output)."""
    try:
        done = subprocess.run(list(map(str, command)), capture_output=True, text=True, timeout=timeout)
        return done.returncode == 0, done.stdout + done.stderr
    except subprocess.TimeoutExpired:
        return False, "time limit"


# --- Checking a candidate before it may go live -------------------------------


def run_check(folder, mode):
    """Run the check harness (rflab/check.c) on a compiled estimator."""
    harness = HOTSWAP_DIR / ("check_asan" if mode == "output" else "check")
    source = PLUGIN / "rflab/check.c"
    if not harness.exists() or harness.stat().st_mtime < source.stat().st_mtime:
        flags = ["-O1", "-g", *ASAN] if mode == "output" else ["-O2"]
        ok, log = run(["gcc", *flags, "-o", harness, source, "-lm"])
        assert ok, log
    library = folder / ("estimator.asan.so" if mode == "output" else "estimator.so")
    ok, out = run([harness, library, mode], timeout=CHECK_TIMEOUT_S)
    if out == "time limit":
        return {"ok": False, "reason": f"time limit of {CHECK_TIMEOUT_S} s exceeded"}
    try:
        return json.loads(out)
    except json.JSONDecodeError:  # the address sanitizer stopped it: keep its first lines
        return {"ok": False, "reason": "memory error: " + " ".join(out.split()[:40])}


def check_estimator(folder):
    """Build and check folder/estimator.c; returns one entry per check."""
    checks = {"name": {"ok": True}}
    source = folder / "estimator.c"

    # Build: once as it will run in the gNB, once with the address sanitizer.
    ok, log = run(["gcc", *CFLAGS, "-o", folder / "estimator.so", source, "-lm"])
    if ok:
        ok, log = run(["gcc", *CFLAGS, *ASAN, "-o", folder / "estimator.asan.so", source, "-lm"])
    checks["build"] = {"ok": ok, "log": log[-2000:]}
    if not ok:
        errors = [line for line in log.splitlines() if "error" in line]
        checks["build"]["reason"] = (errors or log.splitlines() or ["gcc failed"])[0].strip()
        return checks

    # Symbols: exports channel_estimator, imports nothing but math (weak imports
    # count too), and has no writable data, i.e. no state between calls.
    _, symbols = run(["nm", folder / "estimator.so"])
    symbols = [line.split()[-2:] for line in symbols.splitlines()]  # [type, name]
    forbidden = sorted({name.split("@")[0] for kind, name in symbols if kind in "Uwv"} - ALLOWED_SYMBOLS)
    state = sorted({name for kind, name in symbols if kind in "bBdD"} - TOOLCHAIN_DATA)
    exported = ["T", "channel_estimator"] in symbols
    ok = exported and not forbidden and not state
    checks["symbols"] = {"ok": ok, "forbidden": forbidden, "state": state}
    if not ok:
        reasons = [] if exported else ["does not export the function channel_estimator"]
        reasons += [f"calls what is not allowed: {', '.join(forbidden)}"] if forbidden else []
        reasons += [f"keeps state between calls in: {', '.join(state)}"] if state else []
        checks["symbols"]["reason"] = "; ".join(reasons)
        return checks

    # Output and memory, then latency, in a separate process with a time limit.
    checks["output"] = run_check(folder, "output")
    if checks["output"]["ok"]:
        checks["latency"] = run_check(folder, "latency")
        if checks["latency"]["ok"] and checks["latency"]["p99_us"] > LATENCY_BUDGET_US:
            checks["latency"].update(ok=False, reason=f"p99 above the budget of {LATENCY_BUDGET_US} us")
    return checks


# --- The hot-swap folder --------------------------------------------------------


def estimator_folder(name):
    return HOTSWAP_DIR / "estimators" / name


def report_of(name):
    path = estimator_folder(name) / "report.json"
    return json.loads(path.read_text()) if path.exists() else None


def gnb_status():
    """What the gNB says it is running; `error` is set if it does not say anything."""
    path = HOTSWAP_DIR / "status.json"
    try:
        age, status = time.time() - path.stat().st_mtime, json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {"error": "no status.json: is the gNB running with --loader.chest.shlibversion _hotswap?"}
    if age > STATUS_MAX_AGE_S:
        status["error"] = "the gNB stopped updating status.json: is it still running?"
    return status


def active_name():
    path = HOTSWAP_DIR / "active"
    library = path.read_text().strip() if path.exists() else ""
    return library.split(".")[0] if library else "default"


def swap(name):
    """Tell the gNB which estimator to run by writing the `active` file."""
    library = ""
    if name != "default":
        source = estimator_folder(name) / "estimator.so"
        # A name the gNB has never loaded: dlopen() would return a cached handle otherwise.
        library = f"{name}.{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}.so"
        if not (HOTSWAP_DIR / library).exists():  # never overwrite a library the gNB may have loaded
            shutil.copy(source, HOTSWAP_DIR / library)
    tmp = HOTSWAP_DIR / "active.tmp"
    tmp.write_text(library + "\n")
    tmp.rename(HOTSWAP_DIR / "active")


# --- Measurements from the live network ----------------------------------------


def read_stats(seconds):
    """Average uplink throughput, BLER and MCS of the (busiest) UE over `seconds`."""
    socket = zmq.Context.instance().socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"ue_stats")
    socket.setsockopt(zmq.RCVTIMEO, 3000)
    socket.connect(STATS_ADDR)
    samples, end = [], time.time() + seconds
    try:
        while time.time() < end:
            ues = json.loads(socket.recv_multipart()[1])["UE_stats"]
            if ues:
                samples.append(max(ues, key=lambda ue: ue.get("goodput_up", 0)))  # the UE that sends uplink
    except zmq.Again:
        raise RuntimeError(f"no UE statistics from {STATS_ADDR}: is the monitor xApp running?") from None
    finally:
        socket.close(linger=0)
    if not samples:
        raise RuntimeError("no UE in the statistics: is the UE attached? (restart monitor_xapp after a gNB restart)")
    mean = lambda key: sum(ue.get(key, 0) for ue in samples) / len(samples)  # noqa: E731
    stats = {"ul_mbps": round(mean("goodput_up"), 2), "bler": round(mean("bler_up"), 3), "mcs": round(mean("mcs_up"), 1)}
    if stats["ul_mbps"] < 0.1:
        raise RuntimeError("no uplink traffic: start iperf3 on the UE first")
    return stats


def scene_seconds():
    """Duration of one loop of the emulated scene."""
    config = json.loads((CIR_FOLDER / "config.json").read_text())["channel_emulation"]
    return config["num_cirs"] / 14 * SLOT_S  # the scene advances by one slot of 14 CIRs per slot


def watched_swap(name):
    """Hot-swap `name` and watch it; go back if the gNB, the uplink or the latency suffers.

    The watch time also lets the link adaptation settle on the new estimator.
    """
    previous, before = active_name(), read_stats(1)
    swap(name)
    reason, end = None, time.time() + WATCHDOG_S
    try:
        while time.time() < end and not reason:
            now, status = read_stats(1), gnb_status()
            if status.get("error"):
                reason = "gNB: " + status["error"]
            elif now["bler"] > before["bler"] + WATCHDOG_BLER_MARGIN:
                reason = f"uplink BLER rose from {before['bler']} to {now['bler']}"
            elif status.get("active") == name and status.get("p99_us", 0) > LATENCY_BUDGET_US:
                reason = f"live latency p99 of {status['p99_us']} us above the budget of {LATENCY_BUDGET_US} us"
        if not reason and (gnb_status().get("active") != name or not gnb_status().get("calls")):
            reason = f"the gNB did not run {name!r} (the hook covers DMRS type 1 with one layer)"
    except RuntimeError as error:  # e.g. the uplink is gone
        reason = str(error)
    if reason and name != "default":
        swap(previous if previous != name else "default")
        return {"active": active_name(), "watchdog": f"rolled back: {reason}"}
    return {"active": active_name(), "watchdog": reason or "passed"}


def live_change(what):
    """Decorator: run as the only live change, or fail at once with `busy`."""

    def decorate(function):
        @functools.wraps(function)
        def wrapper(name):
            global _busy
            if name != "default" and report_of(name) is None:
                return {"error": f"unknown estimator {name!r}"}
            if name != "default" and not report_of(name)["passed"]:
                return {"error": f"{name!r} has not passed the checks"}
            if not _live.acquire(blocking=False):
                return {"error": f"busy: {_busy}"}
            _busy = f"{what} {name}"
            try:
                return function(name)
            except Exception as error:  # noqa: BLE001 - the agent should see every failure
                return {"error": str(error)}
            finally:
                _busy = None
                _live.release()

        return wrapper

    return decorate


# --- The five tools ---------------------------------------------------------------


def get_template() -> str:
    """Return the template: a least-squares estimator in C with the contract in its comments."""
    return (PLUGIN / "estimators/ls.c").read_text()


def submit_estimator(name: str, c_code: str) -> dict:
    """Register C code under a new name and run the checks: build, symbols, output and memory, latency.

    Returns one entry per check and, if it failed, the first failing check as
    "reason". Only an estimator with "passed": true can be activated or
    evaluated; a failed one may be submitted again under the same name.
    Submitting the code of a passed estimator again returns its stored report.
    Names are lowercase, at most 32 characters.
    """
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", name) or name == "default":
        return {"error": "invalid name: use [a-z][a-z0-9_-]{0,31}, not 'default'"}
    folder = estimator_folder(name)
    if folder.exists():
        previous = report_of(name)
        if previous and previous["passed"] and (folder / "estimator.c").read_text() == c_code:
            return previous  # the same code again, e.g. a notebook that is run twice
        if previous is None or previous["passed"]:  # a passed estimator stays as it was measured
            return {"error": f"{name!r} exists already with other code: pick another name"}
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "estimator.c").write_text(c_code)
    checks = check_estimator(folder)
    report = {"name": name, "passed": all(check["ok"] for check in checks.values()) and "latency" in checks, "checks": checks}
    failed = next((check for check, result in checks.items() if not result["ok"]), None)
    if failed:
        report["reason"] = f"{failed}: {checks[failed].get('reason', 'failed')}"
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    return report


def list_estimators() -> dict:
    """List the registered estimators, which one the gNB runs and its live latency."""
    estimators = {}
    for folder in sorted((HOTSWAP_DIR / "estimators").glob("*")):
        report = report_of(folder.name) or {"passed": False, "checks": {}}
        estimators[folder.name] = {"passed": report["passed"], "p99_us": report["checks"].get("latency", {}).get("p99_us")}
    return {"estimators": estimators, "active": active_name(), "live": gnb_status(), "busy": _busy}


@live_change("activate")
def activate_estimator(name: str) -> dict:
    """Hot-swap an estimator into the running gNB; "default" returns to OAI's own estimator.

    The new estimator is watched for a few seconds. If the uplink BLER jumps or
    its live latency exceeds the budget, the previous estimator is restored.
    """
    return watched_swap(name)


@live_change("evaluate")
def evaluate_estimator(name: str) -> dict:
    """Run an estimator for one loop of the emulated scene, then restore the previous one.

    Returns the mean uplink throughput (Mbit/s), BLER and MCS over the loop and
    the estimator's execution latency in the gNB (p50 / p99 in microseconds).
    """
    previous = active_name()
    try:
        swapped = watched_swap(name)
        if swapped["watchdog"] != "passed":
            return {"error": swapped["watchdog"]}
        seconds = scene_seconds()
        stats, status = read_stats(seconds), gnb_status()
        if status.get("error") or status.get("active") != name:
            return {"error": "gNB: " + (status.get("error") or f"did not run {name!r} until the end")}
        return {"name": name, "seconds": seconds, **stats, "live_p50_us": status.get("p50_us"), "live_p99_us": status.get("p99_us")}
    finally:
        swap(previous)


TOOLS = [get_template, submit_estimator, list_estimators, activate_estimator, evaluate_estimator]


def main():
    import anyio
    from mcp.server.mcpserver import MCPServer

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    HOTSWAP_DIR.mkdir(exist_ok=True)
    HOTSWAP_DIR.chmod(0o777)  # the gNB container writes status.json here, as another user
    for source in sorted((PLUGIN / "estimators").glob("*.c")):  # the shipped estimators
        if not estimator_folder(source.stem).exists():
            print(source.stem, "passed" if submit_estimator(source.stem, source.read_text())["passed"] else "FAILED")

    mcp = MCPServer("agentic-rf-lab", instructions=__doc__)
    for function in TOOLS:
        # Tools run in a worker thread: an evaluation takes a scene loop and must not block other clients.
        async def tool(*a, _function=function, **kw):
            return await anyio.to_thread.run_sync(functools.partial(_function, *a, **kw))

        mcp.tool()(functools.wraps(function)(tool))
    mcp.run(transport="streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
