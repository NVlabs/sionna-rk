#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Integration test for Link Adaptation MAC plugin
#
# Starts the 5G system in rfsim mode, loads each link adaptation
# algorithm variant, runs traffic, and verifies the system remains
# stable. Tests all variants sequentially by restarting the gNB.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
CONFIG_NAME="${CONFIG_NAME:-testing}"

CONFIGS_DIR="$REPO_ROOT/config"
COMMON_CONFIG_DIR="$CONFIGS_DIR/common"
ENV_FILE="$CONFIGS_DIR/$CONFIG_NAME/.env"

IPERF_DURATION=10
IPERF_SERVER="192.168.72.135"
STATS_FILE="$REPO_ROOT/plugins/link_adaptation/link_adaptation_stats_out.csv"

LA_VARIANTS=(
    "_orig"
    "_olla"
    "_mcs_hist_olla"
    "_log"
    "_mcs_hist_log"
)

if [[ ! -f "$ENV_FILE" ]]; then
    echo "Error: .env file not found at $ENV_FILE"
    exit 1
fi

echo "Link Adaptation Integration Test (config: $CONFIG_NAME)"

cd "$COMMON_CONFIG_DIR"

cleanup() {
    RET=$?
    if [ $RET -ne 0 ]; then
        echo "--- oai-gnb (last 80 lines) ---"
        docker logs oai-gnb --tail 80 2>&1 || true
        echo "--- oai-nr-ue (last 30 lines) ---"
        docker logs oai-nr-ue --tail 30 2>&1 || true
    fi

    echo "Cleaning up..."
    docker compose --env-file "$ENV_FILE" down --remove-orphans 2>/dev/null || true
}
trap cleanup EXIT

docker compose --env-file "$ENV_FILE" down --remove-orphans 2>/dev/null || true

# Start 5G Core (shared across all variant tests)
echo "Starting 5G Core..."
docker compose --env-file "$ENV_FILE" up -d mysql oai-amf oai-smf oai-upf oai-ext-dn
sleep 20

test_variant() {
    local variant="$1"
    local lib_name="liblink_adaptation${variant}.so"

    echo ""
    echo "============================================"
    echo "Testing variant: link_adaptation${variant}"
    echo "============================================"

    # Stop gNB and UE from previous run
    docker compose --env-file "$ENV_FILE" stop oai-nr-ue oai-gnb 2>/dev/null || true
    docker compose --env-file "$ENV_FILE" rm -f oai-nr-ue oai-gnb 2>/dev/null || true
    sleep 5

    # Reset the generated output for every variant and allow the configured
    # container user to open the bind-mounted file for writing.
    rm -f "$STATS_FILE"
    touch "$STATS_FILE"
    chmod 666 "$STATS_FILE"

    # Start gNB with this LA variant
    export GNB_EXTRA_OPTIONS="--loader.link_adaptation.shlibversion ${variant}"
    docker compose --env-file "$ENV_FILE" up -d oai-gnb
    for _ in {1..30}; do
        docker logs oai-gnb 2>&1 \
            | grep -qE "Initializing.*link adaptation" \
            && break
        sleep 2
    done

    # Verify the LA library was loaded (the OAI loader does not log successful loads)
    if docker logs oai-gnb 2>&1 | grep -qE "Initializing.*link adaptation"; then
        echo "  PASS: ${lib_name} loaded"
    else
        echo "  FAIL: ${lib_name} NOT loaded"
        docker logs oai-gnb --tail 30
        return 1
    fi

    # Verify the BLER/SNR data tables loaded without errors.
    #
    # A missing file leaves the plugin running with unusable fallback
    # thresholds, while malformed input is rejected and can terminate the gNB.
    # Catch both cases explicitly so neither can pass as a healthy plugin.
    #
    # Matched messages (all emitted from the plugin init/table loaders):
    #   "<func>: open <path>.csv: <reason>"  -> fopen() failure on a data table
    #   "BLER FILE ERROR ..."                -> malformed data table (rows/cols)
    #   "Could not open output log file ..." -> statistics output is unavailable
    INIT_ERRORS=$(docker logs oai-gnb 2>&1 \
        | grep -iE "open[[:space:]].*\.csv:|BLER FILE ERROR|Could not open output log file" || true)
    if [[ -n "$INIT_ERRORS" ]]; then
        echo "  FAIL: ${lib_name} reported initialization errors:"
        echo "$INIT_ERRORS" | sed 's/^/        /'
        return 1
    fi
    echo "  PASS: data tables and statistics output initialized"

    # Verify gNB is still running
    if ! docker ps --format '{{.Names}}' | grep -q oai-gnb; then
        echo "  FAIL: gNB crashed after loading ${lib_name}"
        return 1
    fi
    echo "  PASS: gNB running"

    # Start UE
    docker compose --env-file "$ENV_FILE" up -d oai-nr-ue

    # Wait up to 60 seconds for UE attachment.
    local UE_IP=""
    for _ in {1..30}; do
        UE_IP=$(docker exec oai-nr-ue ip addr show oaitun_ue1 2>/dev/null \
                | grep -oP 'inet \K[\d.]+' || true)
        [[ -n "$UE_IP" ]] && break
        sleep 2
    done

    if [[ -z "$UE_IP" ]]; then
        echo "  FAIL: UE has no IP"
        docker logs oai-nr-ue --tail 20
        return 1
    fi
    echo "  PASS: UE connected ($UE_IP)"

    # Run downlink traffic to exercise LA (MCS selection happens on DL scheduling)
    echo "  Running iperf3 downlink (${IPERF_DURATION}s)..."
    IPERF_OUTPUT=$(docker exec oai-nr-ue \
        iperf3 -t "$IPERF_DURATION" -i 1 -B "$UE_IP" -c "$IPERF_SERVER" -R 2>&1 || true)

    if echo "$IPERF_OUTPUT" | grep -q "receiver"; then
        RECV=$(echo "$IPERF_OUTPUT" | grep "receiver" | awk '{print $5, $6}')
        echo "  PASS: iperf3 received $RECV"
    else
        echo "  FAIL: iperf3 reported no received data"
        echo "$IPERF_OUTPUT"
        return 1
    fi

    # The _orig variant (OAI's default algorithm) writes no statistics file.
    if [[ "$variant" == "_orig" ]]; then
        for c in oai-gnb oai-nr-ue; do
            if ! docker ps --format '{{.Names}}' | grep -q "$c"; then
                echo "  FAIL: $c crashed during traffic"
                return 1
            fi
        done
        echo "  PASS: system stable after traffic"
        return 0
    fi

    # The other variants log old/new MCS decisions. The basic _log variant has no
    # RNTI column, so its MCS columns are shifted left by one.
    local old_mcs_col=5
    local new_mcs_col=6
    if [[ "$variant" == "_log" ]]; then
        old_mcs_col=4
        new_mcs_col=5
    fi

    if [[ ! -s "$STATS_FILE" ]]; then
        echo "  FAIL: no link-adaptation decisions were recorded"
        return 1
    fi

    if awk -F, -v old_col="$old_mcs_col" -v new_col="$new_mcs_col" \
        'NR > 1 && $old_col != $new_col { changed = 1 } END { exit(changed ? 0 : 1) }' \
        "$STATS_FILE"; then
        echo "  PASS: observed an MCS change"
    else
        echo "  FAIL: no MCS change was observed during traffic"
        return 1
    fi

    # Verify both containers survived
    for c in oai-gnb oai-nr-ue; do
        if ! docker ps --format '{{.Names}}' | grep -q "$c"; then
            echo "  FAIL: $c crashed during traffic"
            return 1
        fi
    done
    echo "  PASS: system stable after traffic"

    return 0
}

PASSED=0
FAILED=0

for variant in "${LA_VARIANTS[@]}"; do
    if test_variant "$variant"; then
        PASSED=$((PASSED + 1))
    else
        FAILED=$((FAILED + 1))
        echo "  FAIL: variant ${variant}"
    fi
done

echo ""
echo "============================================"
echo "Results: $PASSED passed, $FAILED failed (of ${#LA_VARIANTS[@]} variants)"
echo "============================================"

if [ "$FAILED" -gt 0 ]; then
    echo "FAIL: Link Adaptation Integration Test"
    exit 1
fi

echo "PASS: Link Adaptation Integration Test"
