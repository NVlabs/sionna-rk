#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Integration test of the Agentic RF Lab in rfsim: start the network with a
# multipath test channel, hot-swap an estimator while uplink traffic runs and
# evaluate it over one loop of the channel. The UE must stay attached.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$PLUGIN_DIR/../.." && pwd)"
CONFIG_NAME="${CONFIG_NAME:-rfsim}"
ENV_FILE="$REPO_ROOT/config/$CONFIG_NAME/.env"
PYTHON="${PYTHON:-python3}"
IPERF_SERVER="192.168.72.135"
source "$REPO_ROOT/scripts/prb_options.sh"

echo "Agentic RF Lab Integration Test (config: $CONFIG_NAME)"

export RFLAB_HOTSWAP_DIR="$PLUGIN_DIR/hotswap"
export RFLAB_CIR_FOLDER="$RFLAB_HOTSWAP_DIR/test_cir"
mkdir -p "$RFLAB_HOTSWAP_DIR" && chmod 777 "$RFLAB_HOTSWAP_DIR"
rm -f "$RFLAB_HOTSWAP_DIR/active" "$RFLAB_HOTSWAP_DIR/status.json"
"$PYTHON" "$SCRIPT_DIR/make_test_cir.py" "$RFLAB_CIR_FOLDER" --slots 16000

cd "$REPO_ROOT/config/common"
cleanup() {
    RET=$?
    if [ $RET -ne 0 ]; then
        echo "❌ Test FAILED — dumping logs"
        echo "--- oai-gnb (last 60 lines) ---"
        docker logs oai-gnb --tail 60 2>&1 || true
        echo "--- oai-nr-ue (last 30 lines) ---"
        docker logs oai-nr-ue --tail 30 2>&1 || true
    fi
    docker compose --env-file "$ENV_FILE" down --remove-orphans 2>/dev/null || true
}
trap cleanup EXIT

docker compose --env-file "$ENV_FILE" down --remove-orphans 2>/dev/null || true
export GNB_EXTRA_OPTIONS="--loader.chest.shlibversion _hotswap --cir-folder /opt/oai-gnb/plugins/rf_lab/hotswap/test_cir"
docker compose --env-file "$ENV_FILE" up -d mysql oai-amf oai-smf oai-upf oai-ext-dn nearRT-RIC
sleep 20
# gNB and UE start together: with a multipath CIR, a soft UE that joins a gNB
# which has been running for a while does not synchronize in rfsim.
docker compose --env-file "$ENV_FILE" up -d oai-gnb oai-nr-ue

UE_IP=""
for _ in {1..45}; do
    UE_IP=$(docker exec oai-nr-ue ip addr show oaitun_ue1 2>/dev/null | grep -oP 'inet \K[\d.]+' || true)
    [[ -n "$UE_IP" ]] && break
    sleep 2
done
[[ -n "$UE_IP" ]] || { echo "❌ UE did not attach"; exit 1; }
echo "✅ UE connected: $UE_IP"
docker compose --env-file "$ENV_FILE" up -d monitor_xapp

docker exec -d oai-nr-ue iperf3 -t 600 -B "$UE_IP" -c "$IPERF_SERVER"   # uplink traffic
sleep 5

# The tools of the MCP server are plain Python functions: call them directly.
"$PYTHON" - <<PYEOF
import sys
sys.path.insert(0, "$PLUGIN_DIR/rflab")
import server

for name in ("ls", "agentic-wiener"):
    if server.report_of(name) is None:
        assert server.submit_estimator(name, (server.PLUGIN / f"estimators/{name}.c").read_text())["passed"], name

swapped = server.activate_estimator("ls")
print("activate ls:", swapped)
assert swapped == {"active": "ls", "watchdog": "passed"}, swapped
live = server.list_estimators()["live"]
assert live["active"] == "ls" and live["calls"] > 0 and not live["error"], live
print("✅ hot-swap: the gNB runs ls,", live)

result = server.evaluate_estimator("agentic-wiener")
print("evaluate agentic-wiener:", result)
assert result.get("ul_mbps", 0) > 0.1 and result["live_p99_us"] > 0, result
assert server.list_estimators()["active"] == "ls"
print("✅ evaluation over one loop, previous estimator restored")

assert server.activate_estimator("default")["active"] == "default"
PYEOF

docker exec oai-nr-ue ip addr show oaitun_ue1 | grep -q "$UE_IP" || { echo "❌ UE lost its connection"; exit 1; }
docker ps --format '{{.Names}}' | grep -q oai-gnb || { echo "❌ gNB crashed"; exit 1; }
echo "✅ UE still attached after the hot-swaps"
echo "Agentic RF Lab integration test PASSED"
