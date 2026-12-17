# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline checks for Orin installation. No root privileges or Jetson required."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("bsp", ["36.3.0", "36.4.4", "36.4.7", "35.6.1"])
def test_jetpack_selection(bsp):
    result = subprocess.run(
        ["bash", "-ec", """
            source scripts/orin-jetpack.sh
            dpkg-query() { echo "$BSP-20250616085344"; }
            sudo() { echo "$*"; }
            check_orin_compute() { [[ $BSP == 36.4.* ]]; }
            prepare_orin_jetpack 0
        """],
        cwd=ROOT, env={"PATH": os.environ["PATH"], "BSP": bsp},
        capture_output=True, text=True,
    )
    if not bsp.startswith("36.4."):
        assert result.returncode != 0
        assert not result.stdout  # No sudo before rejecting an incompatible system.
        return
    assert result.returncode == 0
    assert "cuda-toolkit-12-6" in result.stdout
    assert "tensorrt=10.3.*" in result.stdout
    assert "python3-libnvinfer=10.3.*" in result.stdout
    assert "libopenblas-dev" in result.stdout
    assert "dist-upgrade" not in result.stdout


@pytest.mark.parametrize("board,platform,pool", [
    ("agx-orin", "AGX Orin", "6,7,8,9,10,11"),
    ("orin-nano", "Orin Nano Super", "2,3,4,5"),
])
def test_install_twice(tmp_path, board, platform, pool):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("configure-system.sh",
                 "configure-system.orin.sh", "orin-jetpack.sh", "prb_options.sh"):
        shutil.copy(ROOT / "scripts" / name, scripts)
    # Stub only actions that require hardware, root privileges or downloads.
    with (scripts / "orin-jetpack.sh").open("a") as helper:
        helper.write("\nprepare_orin_jetpack() { :; }\ninstall_orin_python() { :; }\n")
    for name in ("sudo", "install-usrp.sh"):
        stub = scripts / name
        stub.write_text('#!/bin/bash\necho "$*" >> "$HOME/commands"\n'
                        'if [[ $1 == tee ]]; then cat >/dev/null; fi\n')
        stub.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{scripts}:/usr/bin:/bin"}
    command = ["bash", "scripts/configure-system.sh", "--force-platform", board]
    subprocess.run(command, cwd=tmp_path, env=env, check=True)
    profile = tmp_path / ".profile"
    first = profile.read_text()
    assert f'export SRK_PLATFORM="{platform}"' in first
    # PRBs and CPU pools are launch defaults, not profile exports.
    assert "SRK_PRBS" not in first and "SRK_THREAD_POOL" not in first
    subprocess.run(command, cwd=tmp_path, env=env, check=True)
    assert profile.read_text() == first
    commands = (tmp_path / "commands").read_text()
    assert "nvidia-ctk runtime configure --runtime=docker" in commands
    assert "docker.service.d/override.conf" not in commands
    shutil.copytree(ROOT / "config/common/platforms", tmp_path / "config/common/platforms")
    subprocess.run(
        ["bash", "-ec", """
            source ~/.profile
            source scripts/prb_options.sh
            [[ $SRK_PRBS == 24 && $SRK_UE_SSB == 24 && $SRK_THREAD_POOL == "$1" ]]
            [[ $PATH == /usr/local/cuda/bin:/usr/src/tensorrt/bin:* ]]
        """, "bash", pool],
        cwd=tmp_path, env=env, check=True,
    )


@pytest.mark.parametrize("platform", ["AGX Orin", "Orin Nano Super"])
def test_orin_image_builds(tmp_path, platform):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts/build-oai-images.sh", scripts)
    oai = tmp_path / "oai"
    oai.mkdir()
    docker = scripts / "docker"
    docker.write_text("""#!/bin/bash
        set -eu
        [[ $BASE_IMAGE == nvcr.io/nvidia/l4t-jetpack:r36.4.0 ]]
        [[ $BUILD_OPTION == *CMAKE_CUDA_ARCHITECTURES=87* ]]
        [[ $EXTRA_DEB_PKGS == *libsimde-dev* ]]
        [[ $UHD_RUNTIME_PKGS == "libgrpc++1 libprotobuf23" ]]
        [[ $* == *"--build-arg BASE_IMAGE"* && $* == *"--build-arg EXTRA_DEB_PKGS"* ]]
        echo "$*" >> "$HOME/builds"
    """)
    docker.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{scripts}:/usr/bin:/bin",
           "SRK_PLATFORM": platform}
    subprocess.run(["bash", "scripts/build-oai-images.sh", "--ci", "oai"],
                   cwd=tmp_path, env=env, check=True)
    assert (oai / "host_product_family").read_text().strip() == platform
    targets = [line.split("--target ")[1].split()[0]
               for line in (tmp_path / "builds").read_text().splitlines()]
    assert targets == ["ran-base-cuda", "ran-build-cuda", "oai-gnb-cuda",
                       "oai-nr-ue-cuda", "oai-flexric-fixed"]
