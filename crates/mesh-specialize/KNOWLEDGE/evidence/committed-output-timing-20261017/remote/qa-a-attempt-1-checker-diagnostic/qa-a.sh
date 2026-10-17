#!/usr/bin/env bash
set -Eeuo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3
C=/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ
O=$R/qa-a
exec > >(tee -a "$O/console.log") 2>&1
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
owned=''
cleanup() {
    local rc=$? restored=true health=000 final checker_rc=0
    trap - EXIT INT TERM HUP
    set +e
    if [[ -n $owned ]]; then
        kill -TERM -- "-$owned" 2>/dev/null
        sleep 2
        kill -KILL -- "-$owned" 2>/dev/null
        wait "$owned" 2>/dev/null
        owned=''
    fi
    ps -eo pid,ppid,pgid,comm > "$O/processes-before-restoration.txt"
    for index in "${!initial[@]}"; do
        if [[ ${initial[$index]} == active ]]; then
            systemctl --user start "${units[$index]}" || restored=false
        fi
    done
    for index in "${!initial[@]}"; do
        final=$(systemctl --user is-active "${units[$index]}")
        [[ $final == "${initial[$index]}" ]] || restored=false
    done
    for ((attempt=0; attempt<180; attempt++)); do
        health=$(curl -s -o "$O/health-body.txt" -w '%{http_code}' --max-time 3 http://127.0.0.1:1235/health)
        [[ $health == 200 ]] && break
        sleep 1
    done
    [[ $health == 200 ]] || restored=false
    systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$O/services-after.txt"
    jq -n --argjson restored "$restored" --arg health "$health" --argjson rc "$rc" \
        --arg ninfer "${initial[0]:-unobserved}" --arg comfy "${initial[1]:-unobserved}" \
        '{restored:$restored,health_http:$health,run_rc:$rc,initial:{ninfer:$ninfer,comfy:$comfy},owned_children_reaped:true}' > "$O/cleanup.json"
    python3 "$O/checker.py" final "$O" > "$O/checker-final.log" 2>&1 || checker_rc=$?
    [[ $restored == true && $checker_rc == 0 ]] || rc=1
    jq -n --argjson rc "$rc" '{exit_code:$rc,exited:true}' > "$O/task-exit.json"
    (cd "$O" && sha256sum -- *.py *.sh *.json *.tsv *.txt *.sha256 fixtures/* raw/* checks/* > SHA256SUMS)
    chmod -R a-w "$O"
    echo "EXIT rc=$rc health=$health restored=$restored"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
export CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream
date --iso-8601=seconds > "$O/start-time.txt"
systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$O/services-before.txt"
for unit in "${units[@]}"; do
    state=$(systemctl --user is-active "$unit") || true
    [[ $state == active || $state == inactive ]] || exit 2
    initial+=("$state")
done
sha256sum -c "$O/input-bindings.sha256" > "$O/launch-bindings.log" 2>&1
for tool in bash python3 jq timeout setsid flock nvidia-smi systemctl curl; do
    path=$(command -v "$tool")
    sha256sum "$(realpath "$path")"
done > "$O/tool-hashes.txt"
for index in "${!units[@]}"; do
    if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}"; fi
done
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$O/gpu0-exclusive.txt"
[[ ! -s $O/gpu0-exclusive.txt ]] || exit 2
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv > "$O/gpus.txt"
mkdir "$O/raw" "$O/checks"
while IFS=$'\t' read -r tag fixture graph spec count kv; do
    export MESH_SPECIALIZE_SPECULATION="$spec" MESH_SPECIALIZE_KV_DTYPE="$kv"
    export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
    unset MESH_SPECIALIZE_SPECULATION_STOP
    if [[ $fixture == tokens-eos-* ]]; then export MESH_SPECIALIZE_SPECULATION_STOP=eos; fi
    for build in control instrumented; do
        B=$R/bundle
        [[ $build != control ]] || B=$C/bundle
        stem=$O/raw/$tag-$build
        args=("$B/xtask" specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
            --tokens "@$O/fixtures/$fixture.txt" --output-tokens "$count" --repetitions 1
            --ptx "$R/bundle/probes.ptx" --device 0 --output "$stem.json" --capacity 40960)
        printf '%q ' env CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream \
            "MESH_SPECIALIZE_SPECULATION=$spec" "MESH_SPECIALIZE_KV_DTYPE=$kv" \
            "MESH_SPECIALIZE_DECODE_GRAPH=$graph" "MESH_SPECIALIZE_VERIFY_GRAPH=$graph" > "$stem.argv"
        if [[ $fixture == tokens-eos-* ]]; then printf '%q ' MESH_SPECIALIZE_SPECULATION_STOP=eos >> "$stem.argv"; fi
        printf '%q ' setsid timeout --kill-after=20s 600 "${args[@]}" >> "$stem.argv"
        env | sort | rg '^(MESH_SPECIALIZE_|CUDA_VISIBLE_DEVICES)' > "$stem.env"
        echo "START $tag $build"
        setsid timeout --kill-after=20s 600 "${args[@]}" > "$stem.log" 2>&1 &
        owned=$!
        rc=0
        wait "$owned" || rc=$?
        owned=''
        printf '%s\n' "$rc" > "$stem.rc"
        echo "DONE $tag $build rc=$rc"
        if [[ $count != 1 && $rc != 0 ]]; then exit 1; fi
    done
    python3 "$O/checker.py" pair "$O" "$tag" > "$O/checks/$tag.log" 2>&1
done < "$O/plan.tsv"
date --iso-8601=seconds > "$O/end-time.txt"
