#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Integration test for Neural Receiver (TensorRT)
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
CONFIG_NAME="${CONFIG_NAME:-testing}"

# Detect platform for GPU monitoring method
SRK_PLATFORM="${SRK_PLATFORM:-$("$REPO_ROOT/scripts/detect_host.sh" 2>/dev/null || echo "Unknown")}"

# Note: AGX Thor is intentionally NOT a "jetson" platform here. This predicate
# gates the Jetson GPU-load monitoring method (tegrastats/jtop), which is
# unreliable on Thor; Thor-specific handling lives solely in is_thor_platform().
is_jetson_platform() {
    case "$SRK_PLATFORM" in
        "AGX Orin"|"Orin Nano Super") return 0 ;;
        *) return 1 ;;
    esac
}

# AGX Thor lacks a reliable way to measure GPU load (tegrastats GR3D_FREQ is not
# dependable and there is no per-process GPU query), so the GPU-load check is
# skipped on Thor to avoid false failures.
is_thor_platform() {
    [ "$SRK_PLATFORM" = "AGX Thor" ]
}

check_gpu_jetson() {
    local softmodem_running=false
    if docker exec oai-gnb pgrep -f softmodem >/dev/null 2>&1; then
        softmodem_running=true
    fi
    if [ "$softmodem_running" = false ]; then
        return 1
    fi

    # Check GPU utilization via tegrastats
    if command -v tegrastats >/dev/null 2>&1; then
        local tegra_out gpu_load
        tegra_out=$(timeout 2 tegrastats --interval 500 2>/dev/null | head -1)
        gpu_load=$(echo "$tegra_out" | grep -oP 'GR3D_FREQ \K\d+' || echo "0")
        if [ "$gpu_load" -gt 0 ]; then
            echo "✅ Found softmodem using GPU (Jetson tegrastats: GR3D_FREQ ${gpu_load}%)"
            return 0
        fi
    fi

    # Fallback: jtop Python API for process-level GPU detection
    if python3 -c "
from jtop import jtop
import sys
with jtop() as j:
    for proc in j.processes:
        if 'softmodem' in str(proc[-1]):
            sys.exit(0)
sys.exit(1)
" 2>/dev/null; then
        echo "✅ Found softmodem using GPU (Jetson jtop)"
        return 0
    fi

    return 1
}

# Config paths
CONFIGS_DIR="$REPO_ROOT/config"
COMMON_CONFIG_DIR="$CONFIGS_DIR/common"
ENV_FILE="$CONFIGS_DIR/$CONFIG_NAME/.env"

if [[ ! -f "$ENV_FILE" ]]; then
    echo "Error: .env file not found at $ENV_FILE"
    exit 1
fi

echo "Neural Receiver Integration Test (config: $CONFIG_NAME)"

# Change to common config directory for docker-compose
cd "$COMMON_CONFIG_DIR"

IPERF_OUT=""

cleanup() {
    RET=$?
    if [ $RET -ne 0 ]; then
        echo "❌ Test failed."
        docker logs oai-gnb --tail 50 2>&1 || true
    fi

    echo "Cleaning up..."
    docker compose --env-file "$ENV_FILE" down --remove-orphans 2>/dev/null || true
    [ -n "$IPERF_OUT" ] && rm -f "$IPERF_OUT"
}
trap cleanup EXIT

# Stop existing containers
docker compose --env-file "$ENV_FILE" down --remove-orphans 2>/dev/null || true

# Enable Neural Receiver (TRT) with MCS limits (as per tutorial/env)
# Using loader option: --loader.receiver.shlibversion _neural_rx
# And MCS limits to ensure 16-QAM usage (as per docs)
export GNB_EXTRA_OPTIONS="--loader.receiver.shlibversion _neural_rx --MACRLCs.[0].dl_max_mcs 10 --MACRLCs.[0].ul_max_mcs 10"
export GNB_THREAD_POOL="--thread-pool 1"

# Start system
echo "Starting 5G system..."
docker compose --env-file "$ENV_FILE" up -d mysql oai-amf oai-smf oai-upf oai-ext-dn
sleep 20

# Pass environment variables explicitly to ensure they override any .env file settings
# Note: GNB_CONFIG needs to be set if using custom PRBs, but tutorial says default model is for 24 PRBs
# and rfsim config 'gnb.sa.band78.106prbs.conf' uses 106 PRBs.
# Doc says: "You must use a compatible gNB configuration, or re-export the model for a different number of PRBs. For example, use the provided config: GNB_CONFIG=../common/gnb.sa.band78.24prbs.conf"
# So we MUST override GNB_CONFIG for this test.

export GNB_CONFIG="${GNB_CONFIG:-../common/gnb.sa.band78.24prbs.conf}"

docker compose --env-file "$ENV_FILE" up -d oai-gnb
for _ in {1..30}; do
    docker logs oai-gnb 2>&1 \
        | grep -q "Initialized TRT receiver" \
        && break
    sleep 2
done

# Verify Neural Receiver loaded (the OAI loader does not log successful loads)
if docker logs oai-gnb 2>&1 | grep -q "Initialized TRT receiver"; then
    echo "✅ Neural Receiver (TRT) loaded"
else
    echo "❌ Neural Receiver (TRT) NOT loaded"
    docker logs oai-gnb --tail 50
    exit 1
fi

# Start UE and run traffic test
# We need to make sure UE uses matching config/params if necessary.
# But 106PRB UE usually works with 24PRB gNB (it adapts).
docker compose --env-file "$ENV_FILE" up -d oai-nr-ue

# Wait up to 60 seconds for UE attachment.
UE_IP=""
for _ in {1..30}; do
    UE_IP=$(docker exec oai-nr-ue ip addr show oaitun_ue1 2>/dev/null | grep -oP 'inet \K[\d.]+' || true)
    [[ -n "$UE_IP" ]] && break
    sleep 2
done

if [[ -z "$UE_IP" ]]; then
    echo "❌ UE has no IP"
    docker logs oai-nr-ue --tail 30
    exit 1
fi
echo "✅ UE connected: $UE_IP"

# Run iperf3 uplink test in background
# Neural Receiver processes Uplink (PUSCH), so Uplink traffic is essential.
IPERF_DURATION=15
IPERF_BANDWIDTH="${IPERF_BANDWIDTH:-5M}"
IPERF_OUT="$(mktemp -t iperf_out.XXXXXX)"
echo "Running iperf3 test ($IPERF_DURATION s, $IPERF_BANDWIDTH bandwidth)..."
docker exec oai-nr-ue iperf3 -u -t $IPERF_DURATION -i 1 -b $IPERF_BANDWIDTH -B 12.1.1.2 -c 192.168.72.135 > "$IPERF_OUT" 2>&1 &
IPERF_PID=$!

# Check GPU load while iperf is running
echo "Checking GPU usage (platform: $SRK_PLATFORM)..."
SOFTMODEM_DETECTED=false

for i in {1..5}; do
    if is_thor_platform; then
        break
    fi
    if is_jetson_platform; then
        if check_gpu_jetson; then
            SOFTMODEM_DETECTED=true
            break
        fi
    else
        if docker exec oai-gnb nvidia-smi >/dev/null 2>&1; then
            SMI_OUT=$(docker exec oai-gnb nvidia-smi --query-compute-apps=process_name --format=csv,noheader)
            if echo "$SMI_OUT" | grep -q "softmodem"; then
                SOFTMODEM_DETECTED=true
                echo "✅ Found softmodem using GPU"
                break
            fi
        else
            if nvidia-smi --query-compute-apps=process_name --format=csv,noheader | grep -q "softmodem"; then
                SOFTMODEM_DETECTED=true
                echo "✅ Found softmodem using GPU (on host)"
                break
            fi
        fi
    fi
    sleep 1
done

# Wait for iperf to finish
if ! wait "$IPERF_PID"; then
    cat "$IPERF_OUT"
    echo "❌ iperf3 failed"
    exit 1
fi
IPERF_OUTPUT=$(cat "$IPERF_OUT")
echo "$IPERF_OUTPUT"

# Validate Results

# 0. TensorRT engine errors
# The TRT plugins now fail gracefully (no crash) when the .plan is missing or
# was built with an incompatible TensorRT version: the gNB keeps running and
# inference is skipped. That means the run can otherwise look healthy while the
# neural receiver does nothing. Detect those errors explicitly so the test does
# not pass with a broken/unloaded engine. The engine loads lazily on the first
# receive, so this check runs after traffic has exercised it.
TRT_ERRORS=$(docker logs oai-gnb 2>&1 | grep -iE \
    "failed to deserialize engine|no engine available|execution context unavailable|deserializeCudaEngine: Error Code|Version tag does not match" || true)
if [[ -n "$TRT_ERRORS" ]]; then
    echo "❌ TensorRT engine errors detected (plan missing or incompatible):"
    echo "$TRT_ERRORS" | sed 's/^/    /'
    exit 1
fi
echo "✅ No TensorRT engine load errors"

# 1. iperf traffic
if echo "$IPERF_OUTPUT" | grep -q "sender"; then
    echo "✅ iperf3 traffic sent"
else
    echo "❌ iperf3 reported no data sent"
    exit 1
fi

# 2. GPU Load
if is_thor_platform; then
    echo "⏭️  Skipping GPU load check on AGX Thor (no reliable GPU load metric available)"
elif [ "$SOFTMODEM_DETECTED" = "true" ]; then
    echo "✅ GPU load from softmodem verified"
else
    echo "❌ No GPU load detected from softmodem"
    if is_jetson_platform; then
        echo "--- Jetson GPU diagnostics ---"
        tegrastats --interval 500 2>/dev/null | head -1 || true
    else
        nvidia-smi
    fi
    exit 1
fi

# 3. Check for NRX Status Logs
# The log output contains ASCII charts with "PRBs / s" and "Latency"
# We check for the summary line, e.g., "32791.00 PRBs / s" or just "PRBs / s"
if docker logs oai-gnb 2>&1 | grep -q "PRBs / s"; then
    echo "✅ Neural Receiver statistics found in logs"
    # Optional: Print the stats line
    docker logs oai-gnb 2>&1 | grep "PRBs / s" | tail -1
else
    echo "❌ Neural Receiver statistics not found in logs"
    exit 1
fi

echo "✅ Neural Receiver Integration Test PASSED"
