#!/usr/bin/env bash
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
D=$R/target/specialize/${1:?trial}
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
mkdir "$D" || exit 1; cd "$D"
cp $R/target/release/xtask $R/target/specialize/probes.ptx .
sha256sum xtask probes.ptx > hashes.txt
for v in $(env | grep -o "^MESH_SPECIALIZE_[A-Z0-9_]*"); do unset "$v"; done
for kv in ${EXTRA:-}; do export "$kv"; done; env | grep ^MESH_SPECIALIZE_ > "$D/env.txt" || true
source "$work/gpu-exclusive.sh"; gpu_exclusive_begin
for p in ${PROMPTS:-story-128 pg19-512}; do
f=$work/tokens-$p.txt; [ -f /tmp/tokens-$p.txt ] && f=/tmp/tokens-$p.txt; toks=$(cat $f)
for d in ${DEPTHS:-1 4}; do
n=$p-d$d
systemd-run --user --scope --quiet --unit spec-$d-$(date +%s) -p MemoryMax=32G -p MemorySwapMax=0 timeout --kill-after=30s 2400 \
  "$D/xtask" specialize qwen-native-mtp-stream-spec --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
  --tokens "$toks" --depth $d --output-tokens ${OUTPUTS:-256} --ptx "$D/probes.ptx" --device 0 --output "$D/$n.json" > $n.log 2>&1
echo "$n $?" >> exits.txt
done
done
date > finished.txt
