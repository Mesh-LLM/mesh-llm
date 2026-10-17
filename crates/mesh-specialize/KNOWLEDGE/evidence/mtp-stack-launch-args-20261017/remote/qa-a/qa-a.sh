#!/usr/bin/env bash
set -Eeuo pipefail
O=$(dirname "$(realpath "$0")")
R=$(dirname "$O")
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
    sha256sum -c "$O/input-bindings.sha256" > "$O/post-bindings.log" 2>&1 || rc=1
    for index in "${!initial[@]}"; do
        if [[ ${initial[$index]} == active ]]; then systemctl --user start "${units[$index]}" || restored=false; fi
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
    echo "EXIT rc=$rc health=$health restored=$restored"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
date --iso-8601=seconds > "$O/start-time.txt"
deadline=$((SECONDS+43200))
systemctl --user show "${units[@]}" -p Id -p ActiveState -p SubState -p MainPID > "$O/services-before.txt"
for unit in "${units[@]}"; do
    state=$(systemctl --user is-active "$unit") || true
    [[ $state == active || $state == inactive ]] || exit 2
    initial+=("$state")
done
sha256sum -c "$O/input-bindings.sha256" > "$O/pre-bindings.log" 2>&1
for index in "${!units[@]}"; do
    if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}"; fi
done
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$O/gpu0-exclusive.txt"
[[ ! -s $O/gpu0-exclusive.txt ]] || exit 2
nvidia-smi -i 0 -q > "$O/gpu0-before.txt"
while IFS=$'\t' read -r tag fixture graph spec count kv mode phase rep order; do
    [[ $SECONDS -lt $deadline ]] || exit 124
    builds=(baseline candidate)
    [[ $order != BA ]] || builds=(candidate baseline)
    if [[ -f $O/raw/$tag-baseline.rc && -f $O/raw/$tag-candidate.rc ]]; then
        python3 "$O/checker.py" pair "$O" "$tag" > "$O/checks/$tag-resumed.log" 2>&1
        continue
    fi
    for build in "${builds[@]}"; do
        for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
        export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
        export MESH_SPECIALIZE_SPECULATION="$spec" MESH_SPECIALIZE_KV_DTYPE="$kv"
        export MESH_SPECIALIZE_DECODE_GRAPH="$graph" MESH_SPECIALIZE_VERIFY_GRAPH="$graph"
        case "$mode" in
            host-seed-device-suffix) ;;
            device-seed) export MESH_SPECIALIZE_MTP_DEVICE_TOKENS=on MESH_SPECIALIZE_MTP_TEACHER_SEED=on ;;
            host) export MESH_SPECIALIZE_MTP_DEVICE_TOKENS=off ;;
            *) exit 2 ;;
        esac
        if [[ $fixture == tokens-eos-* ]]; then export MESH_SPECIALIZE_SPECULATION_STOP=eos; fi
        stem=$O/raw/$tag-$build
        args=("$R/$build-bundle/xtask" specialize qwen-model-bench --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
            --tokens "@$O/fixtures/$fixture.txt" --output-tokens "$count" --repetitions 1
            --ptx "$R/$build-bundle/probes.ptx" --device 0 --output "$stem.json" --capacity 40960)
        printf '%q ' "${args[@]}" > "$stem.argv"
        env | sort > "$stem.env"
        echo "START $tag $build"
        setsid timeout --kill-after=20s 900 "${args[@]}" > "$stem.log" 2>&1 &
        owned=$!
        echo "$owned" >> "$O/owned-pgids.txt"
        rc=0
        wait "$owned" || rc=$?
        kill -TERM -- "-$owned" 2>/dev/null || true
        kill -KILL -- "-$owned" 2>/dev/null || true
        wait "$owned" 2>/dev/null || true
        owned=''
        printf '%s\n' "$rc" > "$stem.rc"
        echo "DONE $tag $build rc=$rc"
        [[ $rc == 0 ]] || exit 1
    done
    python3 "$O/checker.py" pair "$O" "$tag" > "$O/checks/$tag.log" 2>&1
done < "$O/plan.tsv"
nvidia-smi -i 0 -q > "$O/gpu0-after.txt"
date --iso-8601=seconds > "$O/end-time.txt"
