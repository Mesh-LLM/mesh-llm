#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
B=/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3/bundle
F=/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/item26-b/frozen/matched-prompts.json
M=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
N=/usr/local/cuda-12.8/bin/nsys
exec > >(tee -a "$R/operator.log") 2>&1
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
owned=''
paused=false
cleanup() {
    local rc=$? health=000 restored=true final
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n $owned ]]; then
        kill -TERM -- "-$owned" 2>/dev/null
        sleep 3
        kill -KILL -- "-$owned" 2>/dev/null
        wait "$owned" 2>/dev/null
    fi
    ps -eo pid,ppid,pgid,args > "$R/processes-before-restoration.txt"
    if [[ $paused == true ]]; then
        for index in "${!initial[@]}"; do
            if [[ ${initial[$index]} == active ]]; then
                systemctl --user start "${units[$index]}" || restored=false
            fi
        done
    fi
    for index in "${!initial[@]}"; do
        final=$(systemctl --user is-active "${units[$index]}")
        [[ $final == "${initial[$index]}" ]] || restored=false
    done
    for ((attempt=0; attempt<120; attempt++)); do
        health=$(curl -s -o "$R/health-body.txt" -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
        [[ $health == 200 ]] && break
        sleep 1
    done
    [[ $health == 200 ]] || restored=false
    systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$R/services-after.txt"
    jq -n --argjson restored "$restored" --arg health "$health" --argjson rc "$rc" --arg paused "$paused" \
        '{restored:$restored,health_http:$health,run_rc:$rc,paused:$paused,owned_groups_reaped:true}' > "$R/cleanup.json"
    [[ $restored == true ]] || rc=90
    jq -n --argjson rc "$rc" --arg time "$(date --iso-8601=seconds)" '{exit_code:$rc,exited:true,time:$time}' > "$R/task-exit.json"
    date --iso-8601=seconds
    echo "EXIT rc=$rc restored=$restored health=$health"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { echo 'BLOCKED GPU0 lock busy'; exit 75; }
date --iso-8601=seconds
systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$R/services-before.txt"
for unit in "${units[@]}"; do
    state=$(systemctl --user is-active "$unit") || true
    [[ $state == active || $state == inactive ]] || exit 2
    initial+=("$state")
done
[[ ${initial[0]} == active && ${initial[1]} == inactive ]]
[[ $(systemctl --user show ninfer-qwen38.service -p MainPID --value) == 3024035 ]]
printf '%s  %s\n' \
    0bd7c3494e0e53db83e4cef889b6f32f6634428a29763dc22016336caa43a980 "$B/xtask" \
    0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e "$B/probes.ptx" \
    74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82 "$M" > "$R/input-bindings.sha256"
sha256sum -c "$R/input-bindings.sha256" > "$R/input-bindings-check.log"
"$N" --version > "$R/nsys-version.txt"
"$N" profile --help > "$R/nsys-profile-help.txt"
"$N" status --environment > "$R/nsys-environment.txt" 2>&1
rg -q 'Each value except.*may be appended with a threshold' "$R/nsys-profile-help.txt"
printf '%s\n' 'Help permits per-class nanosecond thresholds: memory:0,sync:0. CPU sampling process-tree, backtrace default lbr. No permission changes.' > "$R/backtrace-policy.txt"
jq -e '[.prompts[] | select(.name == "wiki-32k")] | length == 1' "$F" > "$R/fixture-selection-check.txt"
jq -e '.prompts[] | select(.name == "wiki-32k") | (.tokens | length) == 32767 and all(.tokens[]; type == "number" and . >= 0 and . == floor)' "$F" >> "$R/fixture-selection-check.txt"
jq -r '.prompts[] | select(.name == "wiki-32k") | .tokens | map(tostring) | join(",")' "$F" > "$R/tokens.csv"
sha256sum "$F" "$R/tokens.csv" > "$R/fixture-hashes.txt"
printf '%s\n' "Source $F; select name wiki-32k exactly once; assert 32767 integer IDs; jq map(tostring)|join comma; no retokenization." > "$R/fixture-recipe.txt"
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
paused=true
for index in "${!units[@]}"; do
    if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}"; fi
done
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$R/gpu0-exclusive.txt"
[[ ! -s $R/gpu0-exclusive.txt ]] || { echo 'BLOCKED unowned GPU0 process'; exit 2; }
nvidia-smi -i 0 -q > "$R/gpu0-before.txt"
for kv in bf16 fp8; do
    export MESH_SPECIALIZE_KV_DTYPE="$kv"
    stem=$R/$kv
    args=("$N" profile --trace=cuda --cuda-graph-trace=node --cudabacktrace=memory:0,sync:0 --sample=process-tree --cpuctxsw=none
        --output="$stem" "$B/xtask" specialize qwen-model-bench --artifact "$M" --tokens "@$R/tokens.csv"
        --output-tokens 256 --repetitions 1 --ptx "$B/probes.ptx" --device 0 --output "$stem.json" --capacity 40960)
    printf '%q ' setsid timeout --kill-after=20s 900 "${args[@]}" > "$stem.argv"
    env | sort | rg '^(CUDA_VISIBLE_DEVICES|MESH_SPECIALIZE_)' > "$stem.env"
    echo "START $kv $(date --iso-8601=seconds)"
    setsid timeout --kill-after=20s 900 "${args[@]}" > "$stem.log" 2>&1 &
    owned=$!
    printf '%s\n' "$owned" >> "$R/owned-pgids.txt"
    rc=0
    wait "$owned" || rc=$?
    printf '%s\n' "$rc" > "$stem.rc"
    [[ $rc == 0 ]] || exit "$rc"
    kill -TERM -- "-$owned" 2>/dev/null || true
    owned=''
    jq -e '.completed == true' "$stem.json"
    echo "DONE $kv $(date --iso-8601=seconds)"
done
