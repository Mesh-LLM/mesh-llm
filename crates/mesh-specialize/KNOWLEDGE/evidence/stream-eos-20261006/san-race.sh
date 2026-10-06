#!/usr/bin/env bash
# Per-kernel-group racecheck on the short EOS MTP spec run (item 1c). Whole-model racecheck OOMs host RAM.
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
trial=$R/target/specialize/$1
umask 077
mkdir "$trial" || exit 2
cd "$trial" || exit 2
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
sha256sum "$xtask" "$ptx" > hashes.txt
for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
export MESH_SPECIALIZE_SPECULATION_STOP=eos
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
toks=$(cat /tmp/tokens-eos-short.txt)
groups=(attention causal_attention fp8_a16_ 'fp8_(a8_prefill|prefill_native|quantize)' gdn_ kv_fp8_ native_mtp_ nvfp4_ '(embedding_norm|residual_norm|rms_norm|row_logprob|bf16_ab_decode|probe_shared)')
if [ -n "${GROUPS_LIST:-}" ]; then read -r -a groups <<< "$GROUPS_LIST"; fi
for g in "${groups[@]}"; do
  for d in ${DEPTHS:-1 4}; do
    out=race-d$d-${g//[^A-Za-z0-9_]/_}
    systemd-run --user --scope --quiet --unit "race-$d-$(date +%s)" -p MemoryMax=${MEM:-48G} -p MemorySwapMax=0 \
      timeout --kill-after=30s ${TIMEOUT:-5400} /opt/cuda/bin/compute-sanitizer --tool racecheck --error-exitcode 97 \
      --kernel-name "regex=$g" --racecheck-num-workers 1 --racecheck-memcpy-async no \
      "$xtask" specialize qwen-native-mtp-stream-spec \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "$toks" --depth $d --output-tokens ${OUTPUTS:-8} \
      --ptx "$ptx" --device 0 --output "$trial/$out.json" > "$out.log" 2>&1
    echo "$out $?" >> exits.txt
  done
done
sha256sum "$xtask" "$ptx" > hashes-after.txt
date -Is > finished.txt
