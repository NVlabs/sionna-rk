#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

# suppress outputs from pushd and popd
function pushd() {
  command pushd "$@" > /dev/null
}

function popd() {
  command popd "$@" > /dev/null
}

default_dir=$(realpath $(dirname "${BASH_SOURCE[0]}"))
models_dir=$(realpath ${default_dir}/../../../ext/neural_rx/onnx_models)

# shared helpers for resolving trtexec and the FP16 autocast (v11) path
source "${default_dir}/../../common/build-trt-common.sh"

# defaults
plan_file="${default_dir}/../models/nrx_oai.plan"
onnx_file="${models_dir}/nrx_oai.onnx"
fp16_only=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --fp16-only)
            fp16_only=1
            shift
            ;;
        --plan)
            plan_file="$2"
            shift 2
            ;;
        --onnx)
            onnx_file="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--plan PATH] [--onnx PATH] [--fp16-only]"
            echo "  --plan PATH   Output plan file path (default: plugins/neural_receiver/models/nrx_oai.plan)"
            echo "  --onnx PATH   Input ONNX file path (default: ../../../ext/neural_rx/onnx_models/nrx_oai.onnx)"
            exit 1
            ;;
    esac
done

# normalize paths
plan_file=$(realpath -sm "$plan_file")
onnx_file=$(realpath -sm "$onnx_file")

if [ ! -f "$onnx_file" ]; then
    echo "ONNX model not found: $onnx_file"
    echo "Initialize the ext/neural_rx submodule or pass --onnx PATH."
    exit 1
fi
echo "Using plan file: $plan_file"
echo "Using ONNX file: $onnx_file"

if [[ $fp16_only == 0 ]]; then
    # The generated models directory is absent in a fresh checkout.
    mkdir -p "$(dirname "$plan_file")" || exit 1
    resolve_trtexec || exit 1
    trt_major=$(trt_major_version) || exit 1
    echo "Detected TensorRT major version: ${trt_major}"
fi

# The ONNX grid is fixed at export (neural-rx export --n-size-bwp) and must
# match MAX_BLOCK_LEN in trt_receiver.cpp. 24 PRBs: 288 subcarriers, 432 pilots.
# The batch dimension carries the blocks of wider allocations, up to
# MAX_BATCH_SIZE in trt_receiver.cpp.
block_shapes() {
    echo "received_real:$1x288x13x1,received_imag:$1x288x13x1,ls_channel_real:$1x432x1x1,ls_channel_imag:$1x432x1x1,active_users:$1x1"
}
profile_shapes() {
    echo "--minShapes=$(block_shapes "$1") --optShapes=$(block_shapes "$2") --maxShapes=$(block_shapes "$3")"
}

if [[ $fp16_only == 1 || $trt_major -ge 11 ]]; then
    # TensorRT v11+: strongly-typed networks are the default and the precision
    # build flags / IO format overrides were removed, so we first autocast the
    # ONNX to FP16. The FP16 types (and the int32 DMRS inputs) come from the
    # converted model itself.
    fp16_onnx="${onnx_file%.onnx}.fp16.onnx"

    if ! reuse_fp16_onnx "${onnx_file}" "${fp16_onnx}"; then
        # ModelOpt autocast runs a reference inference to choose per-node precision.
        # The int32 DMRS index inputs need valid values, so we generate calibration
        # data first.
        calib_data=$(mktemp --suffix=.npz)
        trap 'rm -f "${calib_data}"' EXIT
        python3 "${default_dir}/make_calibration_data.py" "${calib_data}" || exit 1

        autocast_fp16 "${onnx_file}" "${fp16_onnx}" --calibration_data "${calib_data}" || exit 1
    fi
    if [[ $fp16_only == 1 ]]; then exit 0; fi

    # Static profiles are faster than a dynamic one, so the block counts of the
    # provided configs get their own: 24 PRBs (1 block), 51 PRBs (3 blocks) and
    # 106 PRBs (5 blocks). The last, dynamic profile serves all other widths.
    "$TRTEXEC" --onnx="${fp16_onnx}" --saveEngine="${plan_file}" \
        --profile=0 $(profile_shapes 1 1 1) --profile=1 $(profile_shapes 3 3 3) \
        --profile=2 $(profile_shapes 5 5 5) --profile=3 $(profile_shapes 2 5 12)
else
    # TensorRT v10 and earlier.
    "$TRTEXEC" --fp16 --onnx="${onnx_file}" --saveEngine="${plan_file}" $(profile_shapes 1 1 12) --inputIOFormats=fp16:chw,fp16:chw,fp16:chw,fp16:chw,fp16:chw,int32:chw,int32:chw --outputIOFormats=fp16:chw
fi
