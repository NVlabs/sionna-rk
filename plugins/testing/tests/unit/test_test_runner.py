import os
from pathlib import Path
import signal
import subprocess
import sys
import time


FRAMEWORK_DIR = Path(__file__).parents[2] / "framework"
sys.path.insert(0, str(FRAMEWORK_DIR))

from manifest_loader import TutorialManifest, TutorialRegistry
from test_runner import TestResult as RunResult, TutorialTestRunner


def test_valid_manifest_has_no_validation_errors(tmp_path):
    manifest = TutorialManifest(
        name="sample",
        description="Valid tutorial manifest",
        path=tmp_path,
    )

    assert manifest.validate() == []


def test_manifest_load_errors_are_reported_by_validation(tmp_path):
    tutorial_dir = tmp_path / "sample"
    tutorial_dir.mkdir()
    (tutorial_dir / "tutorial.yaml").write_text("name: [unterminated")

    errors = TutorialRegistry(tmp_path).validate_all()

    assert "sample" in errors
    assert errors["sample"]


def test_test_run_rejects_invalid_manifests(tmp_path):
    tutorial_dir = tmp_path / "sample"
    tutorial_dir.mkdir()
    (tutorial_dir / "tutorial.yaml").write_text("name: [unterminated")

    runner = TutorialTestRunner(tmp_path)

    try:
        runner.run_all_tests()
    except ValueError as error:
        assert "sample" in str(error)
    else:
        raise AssertionError("Test run accepted an invalid manifest")


def test_duplicate_manifest_names_are_reported(tmp_path):
    for directory in ("first", "second"):
        tutorial_dir = tmp_path / directory
        tutorial_dir.mkdir()
        (tutorial_dir / "tutorial.yaml").write_text(
            "name: duplicate\ndescription: Duplicate fixture\n"
        )

    registry = TutorialRegistry(tmp_path)
    errors = registry.validate_all()

    assert registry.get_tutorial("duplicate").path == tmp_path / "first"
    assert "second" in errors
    assert "duplicate" in errors["second"][0].lower()


def test_channel_emulation_unit_commands_stop_on_failure():
    manifest_path = (
        FRAMEWORK_DIR.parents[1] / "channel_emulation" / "tutorial.yaml"
    )
    command = TutorialManifest.load_from_file(manifest_path).tests["unit"].command
    commands = command.splitlines()

    assert all(line.endswith("&&") for line in commands[:-1])


def test_ric_integration_does_not_ignore_iperf_failure():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ric_xapps"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    iperf_commands = [
        line for line in script_path.read_text().splitlines()
        if "docker exec oai-nr-ue iperf3" in line
    ]

    assert len(iperf_commands) == 1
    assert "|| true" not in iperf_commands[0]


def test_ric_integration_bounds_stats_client_runtime():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ric_xapps"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    client_commands = [
        line for line in script_path.read_text().splitlines()
        if "zmq_stats_client.py" in line
    ]

    assert len(client_commands) == 1
    assert "timeout 30s" in client_commands[0]


def test_ric_integration_requires_uplink_prb_activity():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ric_xapps"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )

    assert 'grep -Eq "PRBs ↑[1-9][0-9]*"' in script_path.read_text()


def test_ric_integration_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ric_xapps"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_ric_integration_polls_for_monitor_initialization():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ric_xapps"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    startup_wait = (
        script_path.read_text()
        .split('up -d monitor_xapp', 1)[1]
        .split("# Verify monitor_xapp is running", 1)[0]
    )

    assert "for _ in {1..30}; do" in startup_wait
    assert "ZeroMQ Publisher started" in startup_wait


def test_data_acquisition_integration_restores_existing_logs():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "data_acquisition"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert 'cp -a "$LOG_IN" "$BACKUP_DIR/demapper_in.txt"' in script
    assert 'cp -a "$BACKUP_DIR/demapper_in.txt" "$LOG_IN"' in script
    assert 'cp -a "$LOG_OUT" "$BACKUP_DIR/demapper_out.txt"' in script
    assert 'cp -a "$BACKUP_DIR/demapper_out.txt" "$LOG_OUT"' in script


def test_data_acquisition_integration_requires_iperf_traffic():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "data_acquisition"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()
    iperf_command = script.split("IPERF_OUTPUT=$(docker exec", 1)[1].split("\n\n", 1)[0]
    iperf_check = script.split(
        'if [[ "$IPERF_STATUS" -eq 0 ]] && echo "$IPERF_OUTPUT" | grep -q "sender"; then', 1
    )[1].split("\nfi", 1)[0]

    assert "|| true" not in iperf_command
    assert "|| IPERF_STATUS=$?" in iperf_command
    assert "exit 1" in iperf_check


def test_data_acquisition_supports_all_uplink_modulations():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "data_acquisition"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()
    capture_source = (
        FRAMEWORK_DIR.parents[1]
        / "data_acquisition"
        / "src"
        / "nr_demapper_capture.c"
    ).read_text()

    assert "--MACRLCs.[0].ul_max_mcs" not in script
    assert 'grep -qE "QPSK|QAM16|QAM64|QAM256"' in script
    for qm, name in ((2, "QPSK"), (4, "QAM16"), (6, "QAM64"), (8, "QAM256")):
        assert f"case {qm}:" in capture_source
        assert f'modulation = "{name}";' in capture_source


def test_neural_demapper_integration_requires_iperf_traffic():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()
    iperf_check = script.split(
        'if echo "$IPERF_OUTPUT" | grep -q "sender"; then', 1
    )[1].split("\nfi", 1)[0]

    assert 'if ! wait "$IPERF_PID"; then' in script
    assert "exit 1" in iperf_check


def test_neural_receiver_integration_requires_iperf_traffic():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_receiver"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()
    iperf_check = script.split(
        'if echo "$IPERF_OUTPUT" | grep -q "sender"; then', 1
    )[1].split("\nfi", 1)[0]

    assert 'if ! wait "$IPERF_PID"; then' in script
    assert "exit 1" in iperf_check


def test_neural_receiver_integration_requires_receiver_statistics():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_receiver"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    statistics_check = script_path.read_text().split(
        'if docker logs oai-gnb 2>&1 | grep -q "PRBs / s"; then', 1
    )[1].split("\nfi", 1)[0]

    assert "exit 1" in statistics_check


def test_neural_receiver_collects_failure_logs_before_teardown():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_receiver"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    cleanup = (
        script_path.read_text()
        .split("cleanup() {", 1)[1]
        .split("}\ntrap cleanup", 1)[0]
    )

    assert cleanup.index("docker logs") < cleanup.index("docker compose")


def test_neural_demapper_collects_failure_logs_before_teardown():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    cleanup = (
        script_path.read_text()
        .split("cleanup() {", 1)[1]
        .split("}\ntrap cleanup", 1)[0]
    )

    assert cleanup.index("docker logs") < cleanup.index("docker compose")


def test_link_adaptation_collects_failure_logs_before_teardown():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "link_adaptation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    cleanup = (
        script_path.read_text()
        .split("cleanup() {", 1)[1]
        .split("}\ntrap cleanup", 1)[0]
    )

    assert cleanup.index("docker logs") < cleanup.index("docker compose")


def test_channel_emulation_collects_failure_logs_before_teardown():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "channel_emulation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    cleanup = (
        script_path.read_text()
        .split("cleanup() {", 1)[1]
        .split("}\ntrap cleanup", 1)[0]
    )

    assert cleanup.index("docker logs") < cleanup.index("docker compose")


def test_link_adaptation_rejects_unwritable_stats_output():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "link_adaptation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )

    assert "Could not open output log file" in script_path.read_text()


def test_link_adaptation_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "link_adaptation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_link_adaptation_polls_for_plugin_initialization():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "link_adaptation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    startup_wait = (
        script_path.read_text()
        .split('up -d oai-gnb', 1)[1]
        .split("# Verify the LA library was loaded", 1)[0]
    )

    assert "for _ in {1..30}; do" in startup_wait
    assert "Initializing.*link adaptation" in startup_wait


def test_channel_emulation_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "channel_emulation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_neural_demapper_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_neural_receiver_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_receiver"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_data_acquisition_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "data_acquisition"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_ldpc_integration_polls_for_ue_attachment():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ldpc_srk_cuda"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()

    assert "for _ in {1..30}; do" in script
    assert "sleep 2" in script


def test_ldpc_integration_polls_for_decoder_initialization():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "ldpc_srk_cuda"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    startup_wait = (
        script_path.read_text()
        .split('up -d oai-gnb', 1)[1]
        .split("# Verify CUDA LDPC initialized", 1)[0]
    )

    assert "for _ in {1..30}; do" in startup_wait
    assert "sleep 2" in startup_wait


def test_channel_emulation_polls_for_plugin_initialization():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "channel_emulation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    startup_wait = (
        script_path.read_text()
        .split('up -d oai-gnb', 1)[1]
        .split("# Verify channel emulator initialized", 1)[0]
    )

    assert "for _ in {1..30}; do" in startup_wait
    assert "Channel Emulator initialized" in startup_wait
    assert "CIR_FILE: Loaded" in startup_wait


def test_neural_demapper_polls_for_plugin_initialization():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    startup_wait = (
        script_path.read_text()
        .split('up -d oai-gnb', 1)[1]
        .split("# Verify Neural Demapper loaded", 1)[0]
    )

    assert "for _ in {1..30}; do" in startup_wait
    assert "Initialized TRT demapper" in startup_wait


def test_neural_receiver_polls_for_plugin_initialization():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_receiver"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    startup_wait = (
        script_path.read_text()
        .split('up -d oai-gnb', 1)[1]
        .split("# Verify Neural Receiver loaded", 1)[0]
    )

    assert "for _ in {1..30}; do" in startup_wait
    assert "Initialized TRT receiver" in startup_wait


def test_channel_emulation_requires_uplink_traffic():
    script_path = (
        FRAMEWORK_DIR.parents[1]
        / "channel_emulation"
        / "tests"
        / "integration"
        / "run_integration.sh"
    )
    script = script_path.read_text()
    uplink_command = script.split("IPERF_UL=$(", 1)[1].split(")", 1)[0]
    uplink_check = script.split(
        'if echo "$IPERF_UL" | grep -q "sender"; then', 1
    )[1].split("\nfi", 1)[0]

    assert "|| true" not in uplink_command
    assert "exit 1" in uplink_check


def test_channel_loader_sources_are_also_compiled_as_c():
    channel_dir = FRAMEWORK_DIR.parents[1] / "channel_emulation"

    for loader in ("file_loader", "zmq_loader"):
        tests_dir = channel_dir / loader / "tests"
        cmake = (tests_dir / "CMakeLists.txt").read_text()

        assert f"add_library(cir_{loader.removesuffix('_loader')}_c_check OBJECT" in cmake
        assert (tests_dir / f"compile_cir_{loader.removesuffix('_loader')}_as_c.c").is_file()


def test_host_demapper_tests_fail_when_host_plan_is_missing():
    test_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "unit"
        / "test_demappers.py"
    )
    host_plan_branch = (
        test_path.read_text()
        .split("if plan_postfix:", 1)[1]
        .split("else:", 1)[0]
    )

    assert "pytest.fail(" in host_plan_branch


def test_demapper_unit_test_avoids_multi_gigabyte_case():
    test_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "unit"
        / "test_demappers.py"
    )
    source = test_path.read_text()

    assert "5000000" not in source
    assert "(1024)" in source


def test_demapper_accuracy_check_does_not_rewrite_llrs():
    test_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_demapper"
        / "tests"
        / "unit"
        / "test_demappers.py"
    )
    source = test_path.read_text()

    assert "np.where(correct_mask" not in source
    assert "np.count_nonzero(correct_mask)" in source


def test_neural_receiver_tests_validate_output_contracts():
    test_path = (
        FRAMEWORK_DIR.parents[1]
        / "neural_receiver"
        / "tests"
        / "unit"
        / "test_receiver.py"
    )
    source = test_path.read_text()

    assert source.count(".shape ==") >= 2
    assert ".dtype == np.float16" in source
    assert ".dtype == np.int16" in source


def test_timeout_terminates_child_processes(tmp_path):
    pid_file = tmp_path / "child.pid"
    runner = TutorialTestRunner(tmp_path)
    result = runner.run_command(
        f"sleep 30 & echo $! > {pid_file}; wait",
        tmp_path,
        timeout=0.1,
    )
    child_pid = int(pid_file.read_text())

    try:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Timed-out child process is still running")
    finally:
        try:
            os.kill(child_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    assert result.result == RunResult.TIMEOUT


def test_run_all_tests_honors_selected_test_types(tmp_path):
    tutorial_dir = tmp_path / "sample"
    tutorial_dir.mkdir()
    (tutorial_dir / "tutorial.yaml").write_text(
        """
name: sample
description: Test selector fixture
tests:
  unit:
    command: "true"
  integration:
    command: "true"
"""
    )

    runner = TutorialTestRunner(tmp_path)
    results = runner.run_all_tests(test_types=["unit"])

    assert [result.test_type for result in results] == ["unit"]


def test_run_all_tests_rejects_unknown_test_types(tmp_path):
    tutorial_dir = tmp_path / "sample"
    tutorial_dir.mkdir()
    (tutorial_dir / "tutorial.yaml").write_text(
        """
name: sample
description: Test selector fixture
tests:
  unit:
    command: "true"
"""
    )

    runner = TutorialTestRunner(tmp_path)

    try:
        runner.run_all_tests(test_types=["typo"])
    except ValueError as error:
        assert "typo" in str(error)
    else:
        raise AssertionError("Unknown test type was accepted")


def test_run_all_tests_rejects_unknown_tutorials(tmp_path):
    tutorial_dir = tmp_path / "sample"
    tutorial_dir.mkdir()
    (tutorial_dir / "tutorial.yaml").write_text(
        """
name: sample
description: Tutorial selector fixture
tests:
  unit:
    command: "true"
"""
    )

    runner = TutorialTestRunner(tmp_path)

    try:
        runner.run_all_tests(tutorial_names=["sample", "typo"])
    except ValueError as error:
        assert "typo" in str(error)
    else:
        raise AssertionError("Unknown tutorial was accepted")


def test_cli_forwards_selected_test_types(tmp_path):
    tutorial_dir = tmp_path / "sample"
    tutorial_dir.mkdir()
    (tutorial_dir / "tutorial.yaml").write_text(
        """
name: sample
description: Test selector fixture
tests:
  unit:
    command: "printf unit-ran"
  integration:
    command: "printf integration-ran"
"""
    )

    result = subprocess.run(
        [
            sys.executable,
            str(FRAMEWORK_DIR / "test_runner.py"),
            "--tutorials-dir",
            str(tmp_path),
            "--type",
            "unit",
            "--verbose",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "unit-ran" in result.stdout
    assert "integration-ran" not in result.stdout
