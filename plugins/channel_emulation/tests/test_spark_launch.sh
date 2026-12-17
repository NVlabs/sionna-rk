#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Exercise the actual launch script without starting containers or transmitting.
set -eu
cd "$(dirname "$0")/../../.."

docker() {
    [[ $1 == compose && " $* " == *" config "* ]] || { echo "Unexpected docker $*" >&2; exit 1; }
    command docker "$@"
}
systemctl() { echo 'Unexpected service change' >&2; exit 1; }
export -f docker systemctl
export SRK_PLATFORM="DGX Spark" SRK_PRBS=106 USRP_SERIAL=test USRP_SERIAL_UE='' XDG_RUNTIME_DIR=/run/user/$UID
unset GNB_TAG FLEXRIC_TAG GNB_IMAGE GNB_EXTRA_OPTIONS GNB_THREAD_POOL SKIP_GUI COMPOSE_FILE
unset SRK_GUI_CPUS SRK_RF_LAB_CPUS SRK_USB_CPU SRK_GUI_MPS_PERCENT CIR_ZMQ_NUM_TAPS
unset SRK_UE_THREAD_POOL
unset SRK_RADIO_CORES SRK_THREAD_POOL SRK_USRP_SAMPLING GNB_CONFIG
preview() { bash scripts/start_system.sh "$@" --dry-run; }
has() { grep -Fq -- "$1" <<< "$result" || { echo "Missing $1 in: $result" >&2; exit 1; }; }
absent() { if grep -Fq -- "$1" <<< "$result"; then echo "Unexpected $1" >&2; exit 1; fi; }
result=$(preview b200)
has '--thread-pool 5,6,7,8,9'
has '--continuous-tx -E'
has '--RUs.[0].num_tp_cores 4'
absent '--cir-zmq'
result=$(GNB_CONFIG="$PWD/config/common/gnb.sa.band78.106prbs.conf" preview b200 --channel-emulation)
absent '--RUs.[0].num_tp_cores'
result=$(preview b200 --channel-emulation)
has 'GUI CPUs: 10-14'
absent '_hotswap'
result=$(SRK_RADIO_CORES='--RUs.[0].ru_thread_core 8' SRK_THREAD_POOL=5,6,7 \
    SRK_GUI_CPUS=12-15 SRK_RF_LAB_CPUS=0-1 SRK_GUI_MPS_PERCENT=25 \
    preview b200 --channel-emulation --rf-lab)
has '--RUs.[0].ru_thread_core 8'
absent '--RUs.[0].num_tp_cores'
has '--thread-pool 5,6,7'
has 'GUI CPUs: 12-15'
has 'RF Lab CPUs: 0-1'
has '25%'
has 'SRK_THREAD_POOL'
has 'serial=test,usb_thread_core=4 '
result=$(SRK_USB_CPU=15 preview b200 --channel-emulation)
has 'serial=test,usb_thread_core=15 '
result=$(SRK_USB_CPU= preview b200 --channel-emulation)
absent 'usb_thread_core'
result=$(SRK_USRP_SAMPLING='' preview b200)
absent '--continuous-tx -E'
result=$(SRK_PRBS=51 preview b200 --channel-emulation --no-gui)
has '--RUs.[0].num_tp_cores 4'
has '--thread-pool 5,6,7,8,9'
absent '--continuous-tx -E'
absent 'GUI CPUs:'
absent 'Shared MPS'
result=$(preview rfsim --channel-emulation --gui-config spark_quectel.yaml)
absent '--RUs.[0].num_tp_cores'
has 'GUI-only MPS: 40%'
result=$(preview b200 --rf-lab)
has 'RF Lab CPUs: 0-3'
has '--loader.chest.shlibversion _hotswap'
absent '--cir-zmq'
result=$(GNB_THREAD_POOL='--thread-pool 12,13' preview b200 --channel-emulation)
has '--thread-pool 12,13'
absent '--thread-pool 5,6,7,8,9'
result=$(GNB_EXTRA_OPTIONS='--cir-zmq-num-taps 12 --loader.chest.shlibversion _hotswap' \
    preview b200 --channel-emulation --rf-lab)
has '--cir-zmq-num-taps 12'
absent '--cir-zmq-num-taps 48'
result=$(SRK_PLATFORM=Jetson SRK_THREAD_POOL=4,5 preview b200)
absent '--RUs.[0].num_tp_cores'
absent 'usb_thread_core'
has '--thread-pool 4,5'
before=$(sha256sum config/rfsim/.env)
result=$(SRK_UE_THREAD_POOL=7,8 CIR_ZMQ_NUM_TAPS=16 GNB_EXTRA_OPTIONS='--foo bar' \
    preview rfsim --channel-emulation --no-gui)
has '--thread-pool 7,8'
has '--rfsim'
has '--foo bar'
has '--cir-zmq-num-taps 16'
[[ $before == "$(sha256sum config/rfsim/.env)" ]]
if preview b200 --unknown >/dev/null 2>&1; then exit 1; fi
if GNB_EXTRA_OPTIONS='--cir-folder /data' preview b200 --channel-emulation >/dev/null 2>&1; then exit 1; fi
if SRK_GUI_MPS_PERCENT=120 preview b200 --channel-emulation >/dev/null 2>&1; then exit 1; fi

# Resolve the actual profile, stopping before service changes.
docker() {
    if [[ ${!#} == --environment ]]; then
        command docker "$@"
    elif [[ ${!#} == -q && $* == *"config -q" ]]; then
        command docker "${@:1:$#-1}" --format json
        exit 42
    else
        echo "Unexpected docker call: $*" >&2
        return 1
    fi
}
export -f docker
check_profile() {
    local profile
    profile=$(bash scripts/start_system.sh b200 --channel-emulation --rf-lab) && exit 1 || [[ $? == 42 ]]
    python3 -c '
import json, sys
output = sys.stdin.read()
services = json.loads(output[output.index("{"):])["services"]
gnb = services["oai-gnb"]
assert gnb["image"] == "oai-gnb-cuda:" + sys.argv[1], gnb["image"]
for service in ("monitor_xapp", "nearRT-RIC"):
    assert services[service]["image"] == "oai-flexric:" + sys.argv[2]
assert services["monitor_xapp"]["environment"]["SRK_MAC_REPORT_EVERY"] == "100"
env = gnb["environment"]
args = env["USE_ADDITIONAL_OPTIONS"]
assert args.count("--cir-zmq-num-taps") == 1 and "--cir-zmq-num-taps 48" in args
assert "--loader.chest.shlibversion _hotswap" in args
assert env["CUDA_MPS_PIPE_DIRECTORY"].endswith("/srk-mps/pipe")
assert env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] == "100"
assert "--ambient-caps=+sys_nice,+ipc_lock,+net_admin" in gnb["entrypoint"]
from pathlib import Path
tables = Path(gnb["working_dir"]) / "plugins/link_adaptation/data/AWGN_results"
assert any(v["target"] == str(tables) and v.get("read_only")
           and (Path(v["source"]) / "bler_sigma_fit.csv").is_file() for v in gnb["volumes"])
' "$1" "$2" <<< "$profile"
}
check_profile latest latest
GNB_TAG=latest check_profile latest latest
GNB_TAG=custom FLEXRIC_TAG=custom-ric check_profile custom custom-ric

# Verify the host commands too, without systemd, MPS or access to hardware.
source scripts/demo.sh
run=(mock_run)
mock_run() { echo "$*"; }
systemctl() { if [[ $2 == show ]]; then echo 101; fi; }
timeout() { echo '101 1 300'; echo '102 2 300'; }
docker() {
    case $1 in
        top) echo '102 nr-softmodem' ;;
        inspect) echo true ;;
        exec) echo "$*" ;;
        *) exit 1 ;;
    esac
}
shared_mps=1 rf_lab=1 root=$PWD python=python3 gui=sionna-rt-gui gui_config=test.yaml
mps_env=()
result=$(SRK_GUI_CPUS=12-15 SRK_RF_LAB_CPUS=0-1 SRK_GUI_MPS_PERCENT=25 start_demo)
has 'taskset -c 0-1 python3 -u plugins/rf_lab/rflab/server.py'
has 'taskset -c 12-15 sionna-rt-gui --config test.yaml'
has 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=25'
result=$(SRK_GUI_CPUS=12-15 SRK_GUI_MPS_PERCENT=25 rf_lab=0 start_demo)
absent 'srk-rflab'
