#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

# functions
function usage() {
    echo "Usage: $0 [-h|--help] [--debug] [--tag <tagname>] [--no-cache] [--ci] [--force-platform <platform>] <openairinterface5g_dir>"
    exit 1
}

function log() {
    echo "$@" | tee -a ${project_root}/build.log
}

function log_separator() {
    log "================================================================================================"
}

function log_check_status() {
    echo "Running: $@" | tee -a ${project_root}/build.log
    "$@" 2>&1 | tee -a ${project_root}/build.log
    ret_val=${PIPESTATUS[0]}
    if [ $ret_val -ne 0 ]; then
        echo "Command failed with exit code $ret_val"
        exit $ret_val
    fi
    return $ret_val
}

function build_radio_image() {
    local target=$1 dockerfile=$2
    log_check_status docker build --progress plain $cache_opts $extra_opts \
        --build-arg "DOCKER_CUSTOM_IMAGE_TAG=$tag" --target "$target" \
        --tag "$target:$tag" --file "$dockerfile" .

    # Thor CI builders use the host's Docker daemon, which has the GPU.
    if [[ $platform == "AGX Thor" ]]; then
        relax_cuda_requirement "$target:$tag"
        log_check_status docker run --rm -i --runtime=nvidia --entrypoint python3 \
            "$target:$tag" - < "$project_root/scripts/check-thor-cuda.py" || exit 1
    fi
}

# Older Jetson Linux releases report a lower CUDA version than the image's
# NVIDIA_REQUIRE_CUDA, and the container runtime then refuses to start it.
# CUDA minor version compatibility still applies; check-thor-cuda.py verifies it.
function relax_cuda_requirement() {
    local image=$1 required host
    required=$(docker image inspect "$image" --format '{{range .Config.Env}}{{println .}}{{end}}' |
        sed -n 's/^NVIDIA_REQUIRE_CUDA=cuda>=\([0-9.]*\).*/\1/p')
    host=$(nvidia-container-cli info 2>/dev/null | sed -n 's/^CUDA version: *//p')
    if [[ -z $required ]]; then
        return 0
    elif [[ -n $host ]]; then
        [[ $(printf '%s\n' "$required" "$host" | sort -V | head -n1) == "$required" ]] && return 0
        log "WARNING: Host CUDA $host is older than CUDA $required required by $image."
    elif [[ $ci == 1 ]]; then
        # CI build containers can't query the host driver; assume it is older.
        log "WARNING: Host CUDA version unknown; assuming it is older than CUDA $required required by $image."
    else
        return 0
    fi
    log "WARNING: Setting NVIDIA_DISABLE_REQUIRE=1 in $image to skip the container runtime check."
    log "WARNING: Upgrading to JetPack 7.2.2 (Jetson Linux 39.2.2) is recommended to remove this workaround."
    printf 'FROM %s\nENV NVIDIA_DISABLE_REQUIRE=1\n' "$image" |
        log_check_status docker build --progress plain --tag "$image" -
}

function build_cuda_images() {
    extra_opts=""
    if [ "${platform}" == "Orin Nano Super" ] || [ "${platform}" == "AGX Orin" ]; then
        # The R36.4 image provides the same TensorRT 10.3 runtime as JetPack 6.2.1.
        export BASE_IMAGE="nvcr.io/nvidia/l4t-jetpack:r36.4.0"
        export BOOST_VERSION="1.74.0"
        export UHD_RUNTIME_PKGS="libgrpc++1 libprotobuf23"
        export EXTRA_DEB_PKGS="gcc-12 g++-12 libsimde-dev"
        export BUILD_OPTION="--cmake-opt -DCMAKE_C_COMPILER=gcc-12 --cmake-opt -DCMAKE_CXX_COMPILER=g++-12 --cmake-opt -DCMAKE_CUDA_ARCHITECTURES=87 --cmake-opt -DAVX2=OFF --cmake-opt -DAVX512=OFF"
        export FLEXRIC_BUILD_OPTIONS="-DCMAKE_C_COMPILER=gcc-12 -DCMAKE_CXX_COMPILER=g++-12"
        extra_opts="--build-arg BASE_IMAGE --build-arg BOOST_VERSION --build-arg EXTRA_DEB_PKGS --build-arg BUILD_OPTION --build-arg FLEXRIC_BUILD_OPTIONS --build-arg UHD_RUNTIME_PKGS"
    fi

    echo "$platform" > ${oai_path}/host_product_family
    echo "Building CUDA images"
    log_separator
    log "CUDA base image"
    # Base image builds from OAI context only
    pushd "$oai_path"
    log_check_status docker build --progress plain \
        $cache_opts $extra_opts --build-arg DOCKER_CUSTOM_IMAGE_TAG=${tag} --target ran-base-cuda --tag ran-base-cuda:${tag} \
        --file docker/Dockerfile.base.ubuntu.cuda .
    popd

    # Build image uses the sionna-rk root as context for the plugins, OAI comes from the named context "oai"
    log_separator
    log "CUDA build image (with plugins)"
    log_check_status docker build --progress plain \
        $cache_opts $extra_opts --build-arg DOCKER_CUSTOM_IMAGE_TAG=${tag} --target ran-build-cuda --tag ran-build-cuda:${tag} \
        --build-context oai=${oai_path} \
        --file ${oai_path}/docker/Dockerfile.build.ubuntu.cuda ${project_root}

    # Remaining images build from OAI context
    pushd "$oai_path"
    log_separator
    log "CUDA gNB"
    build_radio_image oai-gnb-cuda docker/Dockerfile.gNB.ubuntu.cuda

    log_separator
    log "build UE (cuda version)"
    build_radio_image oai-nr-ue-cuda docker/Dockerfile.nrUE.ubuntu.cuda

    log_separator
    log "build FlexRIC"
    log_check_status docker build \
        $cache_opts $extra_opts --build-arg DOCKER_CUSTOM_IMAGE_TAG=${tag} --target oai-flexric-fixed --tag oai-flexric:${tag} \
        --file docker/Dockerfile.flexric.ubuntu .
    popd
}

check_docker_group() {
    if [ "$ci" == "1" ]; then
        return
    fi
    if id -nG "$USER" | grep -qw docker; then
        echo "Checking: $USER is a member of the docker group"
    else
        echo "$USER needs to be a member of the docker group"
        echo "Execute 'sudo usermod -aG docker $USER' and logout and log back in to refresh membership."
        exit 1
    fi
}

# Default values
path="$(pwd)"
tag="latest"
cache_opts=""
debug_opts=""
ci="0"

# Determine project root (parent of the script location)
project_root=$(realpath $(dirname "${BASH_SOURCE[0]}")/../)
# CI builders may not expose the target's DMI information.
platform=${SRK_PLATFORM:-$("$project_root/scripts/detect_host.sh")}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            usage
            ;;
        --tag)
            tag="$2"
            shift 2
            ;;
        --debug)
            # do nothing, progress plain is now default
            shift
            ;;
        --no-cache)
            cache_opts="--no-cache"
            shift
            ;;
        --force-platform)
            platform="$2"
            shift 2
            ;;
        --ci)
            ci="1"
            shift
            ;;
        *)
            path="$1"
            shift
            ;;
    esac
done

check_docker_group

# Convert relative path to absolute path
oai_path=$(realpath -sm "$path")

if [ ! -d "$oai_path" ]; then
    echo "Error: $oai_path does not exist."
    usage
    exit 1
fi

# Use the parsed values
echo "OAI Path: ${oai_path}"
echo "Project Root: ${project_root}"
echo "Tag: ${tag}"
echo "Platform: ${platform}"

# Clear build.log
echo "" > ${project_root}/build.log

# Build CUDA images
build_cuda_images
