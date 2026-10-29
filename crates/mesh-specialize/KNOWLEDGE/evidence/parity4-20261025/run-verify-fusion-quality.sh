#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-verify-fusion-quality.sh ROOT}" && pwd)
OUT="$ROOT/verify-fusion-quality"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
export PYTHONPYCACHEPREFIX="$ROOT/tmp/python" PYTHONDONTWRITEBYTECODE=1
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'VERIFY_QUALITY_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    printf 'VERIFY_QUALITY_BUSY_GPU free_mib=%s\n' "$free"
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
sha256sum "$ROOT/bundle/xtask" "$ROOT/bundle/probes.ptx" > "$OUT/input.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_SCORE_MODE=verify
export MESH_SPECIALIZE_SCORE_LOGITS_HASH=on
for arm in off on repeat; do
    value=on
    if [[ "$arm" == off ]]; then value=off; fi
    printf 'VERIFY_QUALITY_START arm=%s\n' "$arm"
    MESH_SPECIALIZE_VERIFY_FUSED_GDN="$value" timeout --kill-after=15s 7200 \
        "$ROOT/bundle/xtask" specialize qwen-model-score \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
        --streams /home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json \
        --context 512 --stride 256 --ptx "$ROOT/bundle/probes.ptx" --device 0 \
        --output "$OUT/$arm" > "$OUT/$arm.log" 2>&1
done
python3 "$ROOT/src/crates/mesh-specialize/validation/scripts/compare_scores.py" \
    --control "$OUT/off" --candidate "$OUT/on" --repeat "$OUT/repeat" \
    --ninfer "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/ninfer-ppl/ppl-fp8-c512-s256/report.json" \
    --output "$OUT/comparison.json"
jq -e '.verdict == "PASS" and .overall.nll_relative_increase <= 0.001' \
    "$OUT/comparison.json" >/dev/null
printf 'VERIFY_QUALITY_COMPLETE\n'
