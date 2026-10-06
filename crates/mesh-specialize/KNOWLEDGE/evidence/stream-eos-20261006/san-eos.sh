#!/usr/bin/env bash
# Whole-model memcheck/synccheck on a short EOS-stopping MTP spec run (item 1c).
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
for d in ${DEPTHS:-1 4}; do
  for tool in ${TOOLS:-normal memcheck synccheck}; do
    out=eos-short-d$d-$tool
    pre=()
    case "$tool" in
      normal) ;;
      nsys) pre=(/opt/cuda/bin/nsys profile --trace=cuda --force-overwrite=true -o "$trial/$out") ;;
      racecheck) pre=(/opt/cuda/bin/compute-sanitizer --tool racecheck --error-exitcode 97 --kernel-name "regex=${KERNEL:?}" --racecheck-num-workers 1 --racecheck-memcpy-async no); out=$out-${KERNEL//[^A-Za-z0-9_]/_} ;;
      *) pre=(/opt/cuda/bin/compute-sanitizer --tool "$tool" --error-exitcode 97) ;;
    esac
    systemd-run --user --scope --quiet --unit "san-$d-$tool-$(date +%s)" -p MemoryMax=${MEM:-48G} -p MemorySwapMax=0 \
      timeout --kill-after=30s 5400 "${pre[@]}" "$xtask" specialize qwen-native-mtp-stream-spec \
      --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "$toks" --depth $d --output-tokens ${OUTPUTS:-8} \
      --ptx "$ptx" --device 0 --output "$trial/$out.json" > "$out.log" 2>&1
    echo "$out $?" >> exits.txt
  done
done
sha256sum "$xtask" "$ptx" > hashes-after.txt
date -Is > finished.txt
