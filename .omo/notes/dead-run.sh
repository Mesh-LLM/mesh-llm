#!/usr/bin/env bash
# GPU identity check for the dead-code removal stack (.omo/notes/dead-step1..6.patch).
# HEAD bundle  : RT/helper-dead-head  (60197e8029, unmodified)
# Final bundle : RT/helper-dead-gates (60197e8029 + dead-step1..6.patch)
# Runs qwen-model-bench MTP4, pg19-8k, 256 outputs, selectors unset, once per bundle
# per KV dtype (BF16, FP8), and requires identical generated_token_ids and rounds.
set -euo pipefail
: "${EVIDENCE_ROOT:?}"; [[ $EVIDENCE_ROOT == /* ]]
exec 9>/tmp/mesh-specialize-gpu0.lock; flock 9
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
HEAD_B=$RT/helper-dead-head; FINAL_B=$RT/helper-dead-gates; OUT=$EVIDENCE_ROOT
mkdir "$OUT"; export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"; mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
(cd "$HEAD_B" && sha256sum -c SHA256SUMS) > "$OUT/head-bundle.check"
(cd "$FINAL_B" && sha256sum -c SHA256SUMS) > "$OUT/final-bundle.check"
sha256sum "$HEAD_B/xtask" "$HEAD_B/probes.ptx" "$FINAL_B/xtask" "$FINAL_B/probes.ptx" "$0" > "$OUT/inputs.sha256"
cat "$HEAD_B/SOURCE_REVISION" "$FINAL_B/SOURCE_REVISION" > "$OUT/source-revisions.txt"
run() { # name bundle kv
  local n=$1 b=$2 kv=$3
  env MESH_SPECIALIZE_KV_DTYPE=$kv timeout --kill-after=15s 1800 "$b/xtask" specialize qwen-model-bench \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@$RT/inputs/pg19-8k.txt" \
    --output-tokens 256 --repetitions 1 --ptx "$b/probes.ptx" --device 0 --output "$OUT/$n.json" \
    --capacity 40960 > "$OUT/$n.log" 2>&1 || true
  jq -c --arg n "$n" '{n:$n, completed, error, rounds:.repetitions[0].speculation.rounds,
     wall_ms:(if .completed then 1000*.repetitions[0].decode_total_seconds/.repetitions[0].speculation.rounds else null end),
     ids:(.repetitions[0].generated_token_ids // [] | tostring | .[0:40])}' "$OUT/$n.json" | tee -a "$OUT/runs.jsonl"
}
run head-bf16 "$HEAD_B" bf16
run final-bf16 "$FINAL_B" bf16
run head-fp8 "$HEAD_B" fp8
run final-fp8 "$FINAL_B" fp8
ids() { jq -c '.repetitions[0].generated_token_ids' "$OUT/$1.json"; }
rounds() { jq -c '.repetitions[0].speculation.rounds' "$OUT/$1.json"; }
status=0
for kv in bf16 fp8; do
  if jq -e '.completed==true' "$OUT/head-$kv.json" >/dev/null && jq -e '.completed==true' "$OUT/final-$kv.json" >/dev/null \
     && [ "$(ids head-$kv)" != "[]" ] && [ "$(ids head-$kv)" == "$(ids final-$kv)" ] \
     && [ "$(rounds head-$kv)" == "$(rounds final-$kv)" ]; then
    echo "DEAD_IDENTITY_PASS $kv rounds=$(rounds final-$kv)" | tee -a "$OUT/verdict.txt"
  else
    echo "DEAD_IDENTITY_FAIL $kv head_rounds=$(rounds head-$kv) final_rounds=$(rounds final-$kv)" | tee -a "$OUT/verdict.txt"
    status=1
  fi
done
echo DEAD_RUN_DONE status=$status | tee -a "$OUT/verdict.txt"
exit $status
