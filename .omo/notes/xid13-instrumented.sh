#!/usr/bin/env bash
exec 9>/tmp/mesh-specialize-gpu0.lock; flock -w 86400 9 || exit $?
set -uo pipefail

R=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
X=$R/fp8-r80-bundle/xtask
P=$R/nvfp4-depth1-bundle/probes.ptx
SRC=/data/parity4-evidence-20261025/qualification-integration-core-b-20261029/boundary-fp8-auto-cases.json
OUT=$(mktemp -d /data/parity4-evidence-20261025/xid13-instrumented-XXXXXXXX) || exit 1
export TMPDIR="$R/tmp/xid13-instrumented" CUDA_CACHE_PATH="$R/tmp/xid13-instrumented/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
printf 'EVIDENCE=%s\n' "$OUT"
sha256sum "$X" "$P" "$SRC" > "$OUT/inputs.sha256"
# Original cases 52 and 53 are the 8192-token retained-fused depth-1/depth-4
# predecessors; 54 is the failing 32767-token retained-fused depth-1 case.
jq '.[52:55]' "$SRC" > "$OUT/cases-52-54.json" || exit 1
jq -e 'length == 3 and .[0].prompt_tokens == 8192 and .[0].depth == 1 and .[1].prompt_tokens == 8192 and .[1].depth == 4 and .[2].prompt_tokens == 32767 and .[2].depth == 1 and all(.[]; .path == "retained_fused" and .kv == "fp8" and .graph == "auto")' "$OUT/cases-52-54.json" > "$OUT/cases-assertion.json" || exit 1
for k in ${!MESH_SPECIALIZE_@}; do unset "$k"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_KV_DTYPE=fp8
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto MESH_SPECIALIZE_CANONICAL_TARGET=on
printf '%s\n' 'source indices: 52,53,54' 'variants: plain, memcheck, verify-off, decode-off' > "$OUT/manifest.txt"

run() {
  local name=$1 verify=$2 decode=$3 sanitizer=$4 rc before after
  sudo -n dmesg | grep 'Xid' > "$OUT/$name.xid.before" || true
  before=$(wc -l < "$OUT/$name.xid.before")
  if [[ $sanitizer == yes ]]; then
    MESH_SPECIALIZE_VERIFY_GRAPH="$verify" MESH_SPECIALIZE_DECODE_GRAPH="$decode" \
      timeout 14400 /opt/cuda/bin/compute-sanitizer --tool memcheck --launch-timeout 0 --error-exitcode 3 \
      "$X" specialize qwen-prefill-boundary-check \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
      --tokens "@$R/inputs/wiki-32k.txt" --ptx "$P" --device 0 \
      --cases "$OUT/cases-52-54.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1
  else
    MESH_SPECIALIZE_VERIFY_GRAPH="$verify" MESH_SPECIALIZE_DECODE_GRAPH="$decode" \
      timeout 14400 "$X" specialize qwen-prefill-boundary-check \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
      --tokens "@$R/inputs/wiki-32k.txt" --ptx "$P" --device 0 \
      --cases "$OUT/cases-52-54.json" --output "$OUT/$name" > "$OUT/$name.log" 2>&1
  fi
  rc=$?
  sudo -n dmesg | grep 'Xid' > "$OUT/$name.xid.after" || true
  after=$(wc -l < "$OUT/$name.xid.after")
  if (( after >= before )); then
    tail -n +"$((before + 1))" "$OUT/$name.xid.after" > "$OUT/$name.xid.new"
  else
    cp "$OUT/$name.xid.after" "$OUT/$name.xid.new"
  fi
  printf '%s rc=%s new_xid=%s completed_cases=%s summary=%s\n' \
    "$name" "$rc" "$(wc -l < "$OUT/$name.xid.new")" \
    "$(find "$OUT/$name" -maxdepth 1 -name 'case-*.json' 2>/dev/null | wc -l)" \
    "$(jq -c '{all_passed,cases}' "$OUT/$name/summary.json" 2>/dev/null)" | tee -a "$OUT/results.txt"
  if [[ $sanitizer == yes ]]; then
    grep -E 'ERROR SUMMARY|Invalid __global__|Illegal' "$OUT/$name.log" > "$OUT/$name.sanitizer-errors" || true
  fi
}

run plain auto auto no
run memcheck auto auto yes
run verify-off off auto no
run decode-off auto off no
printf 'DONE evidence=%s\n' "$OUT"
