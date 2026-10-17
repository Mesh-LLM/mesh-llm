#!/usr/bin/env bash
set -Eeuo pipefail
D=$(dirname "$(realpath "$0")")
R=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql
exec > "$D/operator.log" 2>&1
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
owned=''
paused=false
command_rc=null
stage=preflight
cleanup() {
    local rc=$? restored=true reaped=true health=000 state
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n $owned ]]; then
        kill -TERM -- "-$owned" 2>/dev/null
        sleep 3
        kill -KILL -- "-$owned" 2>/dev/null
        wait "$owned" 2>/dev/null
        local waited=$?
        if [[ $command_rc == null ]]; then
            command_rc=$waited
            printf '%s\n' "$command_rc" > "$D/command.exit"
            date --iso-8601=seconds > "$D/command-end.txt"
        fi
        if kill -0 -- "-$owned" 2>/dev/null; then reaped=false; fi
    fi
    ps -eo pid,ppid,pgid,sid,args > "$D/processes-before-restoration.txt"
    if [[ $paused == true ]]; then
        for index in "${!initial[@]}"; do
            if [[ ${initial[$index]} == active ]]; then systemctl --user start "${units[$index]}" || restored=false; fi
        done
    fi
    for index in "${!initial[@]}"; do
        state=$(systemctl --user is-active "${units[$index]}")
        [[ $state == "${initial[$index]}" ]] || restored=false
    done
    for ((attempt=0; attempt<120; attempt++)); do
        health=$(curl -s -o "$D/health-body.txt" -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
        [[ $health == 200 ]] && break
        sleep 1
    done
    [[ $health == 200 ]] || restored=false
    systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$D/services-after.txt"
    date --iso-8601=seconds > "$D/end-time.txt"
    jq -n --argjson restored "$restored" --argjson reaped "$reaped" --arg health "$health" --argjson rc "$rc" --argjson command_rc "$command_rc" --arg stage "$stage" '{restored:$restored,owned_groups_reaped:$reaped,health_http:$health,run_rc:$rc,command_rc:$command_rc,stage:$stage}' > "$D/cleanup.json"
    [[ $restored == true && $reaped == true ]] || rc=90
    jq -n --argjson rc "$rc" --argjson command_rc "$command_rc" --arg stage "$stage" '{exited:true,exit_code:$rc,command_rc:$command_rc,stage:$stage}' > "$D/task-exit.json"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
date --iso-8601=seconds > "$D/start-time.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { echo 'BLOCKED GPU0 lock busy'; exit 75; }
systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$D/services-before.txt"
for unit in "${units[@]}"; do
    state=$(systemctl --user is-active "$unit") || true
    [[ $state == active || $state == inactive ]] || exit 2
    initial+=("$state")
done
printf '%s  %s\n' a56051e545b50a588b07bc6737ec22aa127e2e9de667db9f58acfca5a809d701 "$R/bundle/xtask" 0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e "$R/bundle/probes.ptx" > "$D/input-bindings.sha256"
sha256sum -c "$D/input-bindings.sha256" > "$D/input-check.log"
printf '%s\n' 'rows/past/capacity: 2/15/40960, 5/28/40960, 2/31/40960, 5/63/40960, 5/32767/40960. Qheads24 KVheads4 width256 scale0.0625 slots85. Identical deterministic codes/scales/Q. Timing rows5 past32767.' > "$D/fixture-shapes.txt"
for tool in bash jq timeout setsid flock systemctl nvidia-smi; do sha256sum "$(command -v "$tool")"; done > "$D/tool-hashes.sha256"
ps -eo pid,ppid,pgid,sid,args > "$D/processes-before.txt"
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
export CUDA_VISIBLE_DEVICES=0
env | sort > "$D/environment.txt"
printf '%s\n' 'Only GPU0. No clocks/settings/permissions changed. Host MemAvailable must exceed 16GiB after stop, preserving at least 8GiB above an 8GiB MemoryHigh soft throttle. MemoryMax48G MemorySwapMax8G. Synthetic fixture expected under 4GiB.' > "$D/safety-policy.txt"
paused=true
stage=stop_services
for index in "${!initial[@]}"; do
    if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}"; fi
done
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$D/gpu0-exclusive.txt"
[[ ! -s $D/gpu0-exclusive.txt ]] || { echo 'BLOCKED unowned GPU0 compute process'; exit 2; }
cat /proc/meminfo > "$D/memory-after-stop.txt"
available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
(( available >= 16*1024*1024 )) || { echo 'BLOCKED insufficient host memory headroom'; exit 2; }
nvidia-smi -i 0 -q > "$D/gpu0-before.txt"
free_gpu=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free_gpu >= 4096 )) || { echo 'BLOCKED insufficient GPU memory headroom'; exit 2; }
xtask=$R/bundle/xtask
ptx=$R/bundle/probes.ptx
args=(/usr/local/cuda-12.8/bin/nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=false --export=sqlite --output "$D/trace" "$D/target.sh")
printf '%q ' "${args[@]}" > "$D/argv.txt"
stage=device_command
date --iso-8601=seconds > "$D/command-start.txt"
setsid timeout --kill-after=20s 1800 "${args[@]}" > "$D/command-console.log" 2>&1 &
owned=$!
printf '%s\n' "$owned" > "$D/owned-pgid.txt"
ps -eo pid,ppid,pgid,sid,args > "$D/processes-launched.txt"
command_rc=0
wait "$owned" || command_rc=$?
printf '%s\n' "$command_rc" > "$D/command.exit"
date --iso-8601=seconds > "$D/command-end.txt"
kill -TERM -- "-$owned" 2>/dev/null || true
sleep 1
kill -KILL -- "-$owned" 2>/dev/null || true
wait "$owned" 2>/dev/null || true
if kill -0 -- "-$owned" 2>/dev/null; then exit 91; fi
owned=''
stage=result_check
check_rc=0
jq -f "$D/check.jq" "$D/device-result.json" > "$D/check-result.json" 2> "$D/check-error.log" || check_rc=$?
printf '%s\n' "$check_rc" > "$D/check.exit"
[[ $command_rc == 0 ]] || exit "$command_rc"
[[ $check_rc == 0 ]] || exit 92
jq -e '.verdict == "PASS"' "$D/check-result.json" > "$D/check-verdict.log" || exit 93
python3 "$D/analyze.py" > "$D/analyze-console.log" 2>&1
stage=completed
