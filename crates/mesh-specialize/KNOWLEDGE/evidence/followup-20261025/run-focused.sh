#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "${1:?usage: run-focused.sh ROOT ARMS}" && pwd)
ARMS=${2:?usage: run-focused.sh ROOT ARMS}
X=$ROOT/bundle/xtask
P=$ROOT/bundle/probes.ptx
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
OUT=$ROOT/focused
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'FOCUSED busy-lock\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'FOCUSED busy-gpu free_mib=%s\n' "$free"
    exit 2
fi
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-before.txt"
for unit in ninfer-qwen38.service battlecity-comfy.service; do
    printf '%s %s\n' "$unit" "$(systemctl --user is-active "$unit" || true)"
done > "$OUT/services-before.txt"
sha256sum "$X" "$P" "$ARMS" > "$OUT/input-hashes.txt"

mapfile -t arms < <(awk 'NF && $1 !~ /^#/' "$ARMS")
(( ${#arms[@]} > 0 )) || exit 2
for rep in 1 2; do
    for ((slot=0; slot<${#arms[@]}; slot++)); do
        index=$slot
        if (( rep == 2 )); then index=$((${#arms[@]} - 1 - slot)); fi
        IFS='|' read -r label settings <<< "${arms[$index]}"
        [[ "$label" =~ ^[a-z0-9-]+$ ]] || exit 2
        read -r -a extra <<< "$settings"
        for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
        report=$OUT/$label-r$rep.json
        printf 'FOCUSED start %s rep=%s\n' "$label" "$rep"
        env CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream \
            MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_KV_DTYPE=fp8 \
            "${extra[@]}" timeout --kill-after=15s 900 \
            "$X" specialize qwen-model-bench --artifact "$MODEL" \
            --tokens "@$ROOT/inputs/pg19-8k.txt" --output-tokens 16 \
            --repetitions 1 --ptx "$P" --device 0 --output "$report" \
            --capacity 40960 > "$OUT/$label-r$rep.log" 2>&1
        jq -e '.completed == true and (.repetitions | length == 1)
            and (.repetitions[0].generated_token_ids | length == 16)' "$report" >/dev/null
        if [[ "$label" == head* ]]; then
            cmp <(jq -c '.repetitions[0] | {generated_token_ids,final_cursor_past}' "$OUT/base-r1.json") \
                <(jq -c '.repetitions[0] | {generated_token_ids,final_cursor_past}' "$report")
        fi
        jq -c --arg arm "$label" --argjson rep "$rep" \
            '{arm:$arm,rep:$rep,measurement:.repetitions[0]}' "$report" >> "$OUT/samples.jsonl"
        printf 'FOCUSED done %s rep=%s\n' "$label" "$rep"
    done
done
docker ps --format '{{.Names}} {{.Status}}' > "$OUT/containers-after.txt"
for unit in ninfer-qwen38.service battlecity-comfy.service; do
    printf '%s %s\n' "$unit" "$(systemctl --user is-active "$unit" || true)"
done > "$OUT/services-after.txt"
printf 'FOCUSED_COMPLETE\n'
