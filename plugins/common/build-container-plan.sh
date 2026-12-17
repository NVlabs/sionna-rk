#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail
root=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../..")
plugin=${1:?Expected neural_receiver or neural_demapper}
case "$plugin" in
    neural_receiver)
        model=ext/neural_rx/onnx_models/nrx_oai.onnx
        ;;
    neural_demapper)
        model=plugins/neural_demapper/models/neural_demapper.2xfloat16.onnx
        ;;
    *) echo "Unknown TensorRT plugin: $plugin" >&2; exit 1 ;;
esac

script="plugins/$plugin/scripts/build-trt-plans.sh"
# Compose resolves both the selected .env file and exported image/tag overrides.
gnb=$(docker compose -f "$root/config/common/docker-compose.yaml" \
    --env-file "$root/config/${CONFIG_NAME:-testing}/.env" config --format json |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["services"]["oai-gnb"]["image"])')
image="ran-build-cuda:${gnb##*:}"
options=()
platform=${SRK_PLATFORM:-$("$root/scripts/detect_host.sh")} || platform=Unknown
if [[ $platform == "AGX Thor" ]]; then
    # Build in the exact runtime that will deserialize the plan.
    image=$gnb
    options=(--user "$(id -u):$(id -g)" -e HOME=/tmp)

    # Thor's runtime image has trtexec but not ModelOpt. A TensorRT 10
    # host build does not produce the typed ONNX needed by TensorRT 11.
    fp16="$root/${model%.onnx}.fp16.onnx"
    if [[ ! -s $fp16 || $root/$model -nt $fp16 || $root/$model.data -nt $fp16 ]]; then
        "$root/$script" --fp16-only
    fi
fi

# Replace the previous plan only after trtexec completes successfully.
models="$root/plugins/$plugin/models"
mkdir -p "$models"
plan="${model##*/}"
plan="${plan%.onnx}.plan"
tmp=$(mktemp "$models/$plan.XXXXXX")
trap 'rm -f "$tmp"' EXIT
echo "Building $plugin plan with $image"
docker run --rm --runtime=nvidia "${options[@]}" \
    -v "$root/plugins:/mnt/plugins" -v "$root/ext/neural_rx:/mnt/ext/neural_rx" \
    --entrypoint /bin/bash "$image" "/mnt/$script" --onnx "/mnt/$model" \
    --plan "/mnt/plugins/$plugin/models/${tmp##*/}"
test -s "$tmp"
chmod 644 "$tmp"
mv -f "$tmp" "$models/$plan"
