#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Resolve real B2xx Compose profiles without starting services or transmitting.
set -eu
cd "$(dirname "$0")/../../.."
export USRP_SERIAL=test USRP_SERIAL_UE=''
unset SRK_RADIO_CORES SRK_THREAD_POOL SRK_USRP_SAMPLING GNB_CONFIG GNB_THREAD_POOL GNB_EXTRA_OPTIONS COMPOSE_FILE

docker() {
    if [[ $* == *" config --environment" ]]; then
        command docker "$@"
    elif [[ $* == *" config -q" ]]; then
        command docker "${@:1:$#-1}" --format json >&3
    else
        echo "Unexpected docker call: $*" >&2
        exit 1
    fi
}
export -f docker

check() {
    local profile
    if [[ -z $2 ]]; then
        # Simulate a fresh shell: Compose needs the detected platform as well.
        profile=$(
            unset SRK_PLATFORM SRK_PRBS
            function scripts/detect_host.sh { echo "AGX Thor"; }
            source scripts/start_system.sh b200 --dry-run 3>&1 >/dev/null
        )
    else
        profile=$(SRK_PLATFORM="$1" SRK_PRBS="$2" bash scripts/start_system.sh b200 --dry-run 3>&1 >/dev/null)
    fi
    python3 -c '
import json, re, sys
from pathlib import Path

platform, prbs, pool, workers = sys.argv[1:]
services = json.load(sys.stdin)["services"]
gnb = services["oai-gnb"]
args = gnb["environment"]["USE_ADDITIONAL_OPTIONS"].split()
assert args[args.index("--thread-pool") + 1] == pool
assert "--continuous-tx" in args
assert ("-E" in args) == (prbs == "106")
path = next(v["source"] for v in gnb["volumes"] if v["target"] == "/opt/oai-gnb/etc/gnb.conf")
assert Path(path) == Path(f"config/common/gnb.sa.band78.{prbs}prbs.conf").resolve()
config = Path(path).read_text()

def setting(key):
    option = "--RUs.[0]." + key
    if option in args:
        return args[args.index(option) + 1]
    return re.search(rf"^\s*{key}\s*=\s*([^;]+);", config, re.M)[1]

assert setting("L1_rx_thread_core") == "1" and setting("L1_tx_thread_core") == "2"
assert setting("ru_thread_core") == "3"
active = json.loads(setting("tp_cores"))[:int(setting("num_tp_cores"))]
assert active == json.loads(workers), (platform, prbs, active)
print(f"{platform} B200 {prbs} PRBs: OK")
' "$1" "${5:-$2}" "$3" "$4" <<< "$profile"
}

# Thor without a bandwidth override should select the 51-PRB profile.
check "AGX Thor" "" 9,10,11,12,13 '[4,5,6,7]' 51
for prbs in 24 51 106; do
    check "AGX Thor" "$prbs" 9,10,11,12,13 '[4,5,6,7]'
    check "DGX Spark" "$prbs" 5,6,7,8,9 '[4,5,6,7]'
done
for prbs in 24 51; do
    check "AGX Orin" "$prbs" 6,7,8,9,10,11 '[4,5]'
    check "Orin Nano Super" "$prbs" 2,3,4,5 '[4,5]'
done
SRK_THREAD_POOL=8,9 SRK_RADIO_CORES='--RUs.[0].num_tp_cores 2' \
    check "AGX Thor" 106 8,9 '[4,5]'
