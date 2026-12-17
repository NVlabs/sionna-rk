# SPDX-License-Identifier: Apache-2.0
# Host-side demo services. The network itself always starts in start_system.sh.

stop_demo_unit() {
    local unit=$1
    if systemctl --user is-active --quiet "$unit" 2>/dev/null; then
        systemctl --user stop "$unit"
    elif systemctl --user is-failed --quiet "$unit" 2>/dev/null; then
        systemctl --user reset-failed "$unit"
    else
        return 0
    fi
    # Transient names cannot be reused until systemd unloads the stopped unit.
    for _ in {1..50}; do
        [[ -z $(systemctl --user list-units --all --no-legend "$unit.service") ]] && return
        sleep 0.1
    done
    echo "Timed out waiting for $unit.service to unload" >&2
    return 1
}

select_b210() {
    local dev serials=()
    if [[ -n ${USRP_SERIAL:-} ]] || grep -q '^USRP_SERIAL=' "$env_file"; then
        return
    fi
    for dev in /sys/bus/usb/devices/*; do
        if [[ -r $dev/serial && $(<"$dev/idVendor") == 2500 && $(<"$dev/idProduct") == 0020 ]]; then
            serials+=("$(<"$dev/serial")")
        fi
    done
    if (( ${#serials[@]} == 1 )); then
        export USRP_SERIAL="${serials[0]}"
    elif (( ! dry_run )); then
        die "Set USRP_SERIAL to select a B210."
    fi
}

prepare_demo() {
    python="${VIRTUAL_ENV:-$root/env}/bin/python"
    if (( rf_lab )); then
        [[ -x $python ]] || die "Check the Python virtual environment."
    fi
    if (( rf_lab )) || [[ -n $gui_config ]]; then
        [[ $UID != 0 ]] || die "Start demo services as your desktop user."
        systemctl --user show-environment >/dev/null
    fi
    if [[ -n $gui_config ]]; then
        systemctl --user show-environment | grep '^DISPLAY=' >/dev/null || die "Log into the desktop first."
        if [[ -n ${SRK_GUI_CPUS:-} ]]; then taskset -c "$SRK_GUI_CPUS" true; fi
    fi
    if (( rf_lab )) && [[ -n ${SRK_RF_LAB_CPUS:-} ]]; then taskset -c "$SRK_RF_LAB_CPUS" true; fi
    if (( shared_mps )); then
        docker image inspect "$gnb_image:$gnb_tag" "oai-flexric:$flexric_tag" >/dev/null
    fi
    if [[ -n $gui_config ]]; then
        gui=$(command -v sionna-rt-gui || true)
        gui=${gui:-${python%/*}/sionna-rt-gui}
        [[ -x $gui ]] || die "Install sionna-rt-gui or activate its environment."
        # Reject a preset the installed GUI cannot load before stopping the gNB.
        "${gui%/*}/python" -c 'import sys; from sionna_rt_gui.config import load_config; load_config(sys.argv[1])' \
            "$gui_config" || die "The installed sionna-rt-gui cannot load $gui_config."
    fi
    stop_demo_unit srk-raytracer
    stop_demo_unit srk-rflab
    if (( shared_mps )) || systemctl --user is-active --quiet srk-shared-mps 2>/dev/null; then
        "${compose[@]}" stop -t 6 monitor_xapp oai-gnb
        stop_demo_unit srk-shared-mps
    fi
    if (( shared_mps )); then start_demo_mps; fi
}

start_demo_mps() {
    export CUDA_MPS_PIPE_DIRECTORY="$SRK_MPS_DIR/pipe" CUDA_MPS_LOG_DIRECTORY="$SRK_MPS_DIR/log"
    install -d -m 700 "$SRK_MPS_DIR" "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    mps_env=(--setenv="CUDA_MPS_PIPE_DIRECTORY=$CUDA_MPS_PIPE_DIRECTORY"
             --setenv="CUDA_MPS_LOG_DIRECTORY=$CUDA_MPS_LOG_DIRECTORY")
    "${run[@]}" --unit=srk-shared-mps "${mps_env[@]}" /usr/bin/nvidia-cuda-mps-control -f
    # A stale socket can survive shutdown. Require a controller response.
    local deadline=$((SECONDS + 10))
    until timeout 2 nvidia-cuda-mps-control <<< get_default_active_thread_percentage 2>/dev/null |
            grep -Eq '^100(\.0+)?$'; do
        (( SECONDS < deadline )) || die "Expected an unrestricted MPS controller."
        sleep 0.1
    done
}

verify_shared_mps() {
    local gui_pid gnb_pid clients
    gui_pid=$(systemctl --user show srk-raytracer -p MainPID --value)
    gnb_pid=$(docker top oai-gnb -eo pid,comm | awk '$2=="nr-softmodem" && !pid {pid=$1} END {print pid}')
    for _ in {1..60}; do
        systemctl --user is-active --quiet srk-raytracer || die "Ray tracer failed."
        systemctl --user is-active --quiet srk-shared-mps || die "Shared MPS failed."
        if (( rf_lab )); then
            systemctl --user is-active --quiet srk-rflab || die "RF Lab failed."
        fi
        clients=$(timeout 3 nvidia-cuda-mps-control <<< ps)
        if awk -v gui="$gui_pid" -v gnb="$gnb_pid" '
            $1==gui {a=$3} $1==gnb {b=$3} END {exit !(a && a==b)}
        ' <<< "$clients"; then
            [[ $(docker inspect --format '{{.State.Running}}' monitor_xapp) == true ]] || die "monitor_xapp exited."
            echo "$clients"
            return
        fi
        sleep 1
    done
    die "Shared MPS startup failed. Check docker logs oai-gnb and journalctl --user -u srk-raytracer."
}

start_demo() {
    local -a pin=() gui_args=()
    if (( rf_lab )); then
        if [[ -n ${SRK_RF_LAB_CPUS:-} ]]; then pin=(/usr/bin/taskset -c "$SRK_RF_LAB_CPUS"); fi
        "${run[@]}" --unit=srk-rflab "${pin[@]}" "$python" -u plugins/rf_lab/rflab/server.py \
            --host 127.0.0.1 --port 8000
    fi
    [[ -n $gui_config ]] || return 0
    gui_args=("$gui" --config "$gui_config")
    if [[ -z ${SRK_GUI_CPUS:-} ]]; then gui_args+=(--priority); fi
    if (( shared_mps )); then
        mps_env+=(--setenv=__GL_SYNC_TO_VBLANK=0 --setenv=OPENBLAS_NUM_THREADS=1
                  --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1)
    else
        # The standard gNB runs as root. Start MPS after it, for the GUI only.
        start_demo_mps
    fi
    if [[ -n ${SRK_GUI_CPUS:-} ]]; then gui_args=(/usr/bin/taskset -c "$SRK_GUI_CPUS" "${gui_args[@]}"); fi
    "${run[@]}" --unit=srk-raytracer "${mps_env[@]}" --setenv=CUDA_DEVICE_MAX_CONNECTIONS=1 --setenv=PYTHONUNBUFFERED=1 \
        --setenv=CUDA_MPS_CLIENT_PRIORITY=1 --setenv="CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$SRK_GUI_MPS_PERCENT" \
        "${gui_args[@]}"
    if (( shared_mps )); then verify_shared_mps; fi
}

start_sim_traffic() {
    local ip deadline=$((SECONDS + 120))
    until ip=$(docker exec oai-nr-ue ip -4 addr show oaitun_ue1 2>/dev/null | grep -oP 'inet\s+\K[\d.]+'); do
        (( SECONDS < deadline )) || die "Software UE did not obtain an IP."
        sleep 2
    done
    echo "Starting downlink iperf3 on simulated UE $ip."
    docker exec -d oai-nr-ue iperf3 -t 86400 -i 1 -B "$ip" -c 192.168.72.135 -R
    sleep 2
    docker exec oai-nr-ue pgrep -f 'iperf3.*192.168.72.135' >/dev/null || die "iperf3 exited."
}
