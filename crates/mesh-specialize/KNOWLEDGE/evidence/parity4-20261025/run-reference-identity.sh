#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-reference-identity.sh ROOT}" && pwd)
LABEL=${2:-reference-identity}
[[ "$LABEL" =~ ^[a-z0-9-]+$ ]] || exit 2
OUT="$ROOT/$LABEL"
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
SERVER="$NI/build/rtx5090-dev/apps/ninfer-serve"
CLIENT="$ROOT/gdn-t5-bundle/xtask"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
export CUDA_VISIBLE_DEVICES=0 NINFER_TRIAL_KEY=local-reference-diagnostic
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'REFERENCE_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
[[ $(git -C "$NI" rev-parse HEAD) == 2c94555b8a74c3feff25df8a50b767c22961e559 ]]
sha256sum "$SERVER" "$CLIENT" > "$OUT/inputs.sha256"
server_pid=''
drainer_pid=''
cleanup() {
    if [[ -n "$server_pid" ]]; then
        kill -TERM "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    if [[ -n "$drainer_pid" ]]; then wait "$drainer_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
for mode in plain mtp4; do
    extra=(--spec none)
    if [[ "$mode" == mtp4 ]]; then extra=(--spec mtp --draft-tokens 4 --proposal-head optimized); fi
    printf 'REFERENCE_START mode=%s\n' "$mode"
    coproc NINFER_SERVER {
        exec "$SERVER" /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
            --host 127.0.0.1 --port 18239 --model-id qwen3.8-27b \
            --max-context 40960 --context-capacity auto --max-concurrency 1 \
            --prefill-chunk 2048 --no-prefix-reuse --temperature 0 --seed 0 \
            --presence-penalty 0 --frequency-penalty 0 --no-thinking --kv-dtype fp8 \
            --chat-template "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/matched/frozen/chat_template.jinja" \
            --request-log-jsonl "$OUT/$mode-requests.jsonl" "${extra[@]}" 2>&1
    }
    server_pid=$NINFER_SERVER_PID
    exec {server_output}<&"${NINFER_SERVER[0]}"
    ready=false
    while IFS= read -r -t 300 line <&"$server_output"; do
        printf '%s\n' "$line" >> "$OUT/$mode-server.log"
        if [[ "$line" == *'listening on http://127.0.0.1:18239'* ]]; then ready=true; break; fi
    done
    [[ "$ready" == true ]] || { printf 'REFERENCE_NOT_READY\n'; exit 2; }
    # Drain the remaining live pipe, not a polled log file, while the client runs.
    while IFS= read -r line <&"$server_output"; do
        printf '%s\n' "$line" >> "$OUT/$mode-server.log"
    done &
    drainer_pid=$!
    "$CLIENT" specialize baseline --plan "$ROOT/inputs/reference-$mode-plan.json" \
        --output "$OUT/$mode-client" > "$OUT/$mode-client.log" 2>&1
    cleanup
    server_pid=''
    drainer_pid=''
    exec {server_output}<&-
    jq -s '[.[] | select(.event == "request_done")][-1].result.generated_token_ids' \
        "$OUT/$mode-requests.jsonl" > "$OUT/$mode-ids.json"
    jq -e 'type == "array" and length > 0' "$OUT/$mode-ids.json" >/dev/null
    printf 'REFERENCE_DONE mode=%s\n' "$mode"
done
printf 'REFERENCE_IDENTITY_COMPLETE\n'
