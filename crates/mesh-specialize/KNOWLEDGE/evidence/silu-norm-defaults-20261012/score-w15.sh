#!/bin/bash
set -u
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
xtask=$R/target/release/xtask; ptx=$S/probes.ptx
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
streams=$work/ppl-slice-streams.json
trial=$S/$1; mkdir $trial || exit 2; cd $trial
for v in $(env | grep -o "^MESH_SPECIALIZE_[A-Z0-9_]*"); do unset $v; done
sha256sum $xtask $ptx $artifact > hashes.txt
declare -A cand
cand[dctl]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode"
cand[drep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode"
cand[vctl]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify"
cand[vrep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify"
cand[f8]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_KV_DTYPE=fp8"
cand[f8rep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_KV_DTYPE=fp8"
cand[repeat]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode"
cand[grms]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_GATED_RMSNORM=on"
cand[fp8]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_KV_DTYPE=fp8"
cand[verify]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify"
cand[vfused]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify MESH_SPECIALIZE_GDN_FUSED_RECORD=on"
cand[nd]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_NORM_KERNEL=v2"
cand[ndrep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_NORM_KERNEL=v2"
cand[nv]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify MESH_SPECIALIZE_NORM_KERNEL=v2"
cand[nvrep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify MESH_SPECIALIZE_NORM_KERNEL=v2"
cand[nf8]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_NORM_KERNEL=v2"
cand[nf8rep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_NORM_KERNEL=v2"
cand[vfg]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify MESH_SPECIALIZE_VERIFY_FUSED_GDN=on"
cand[vfgrep]="MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SCORE_MODE=verify MESH_SPECIALIZE_VERIFY_FUSED_GDN=on"
source $work/gpu-exclusive.sh; gpu_exclusive_begin
for name in ${ORDER:-dctl vctl f8 drep vrep f8rep}; do
  env MESH_SPECIALIZE_SCORE_LOGITS_HASH=on ${cand[$name]} systemd-run --user --scope --quiet --unit score-$name-$(date +%s) -p MemoryMax=16G -p MemorySwapMax=0 timeout --kill-after=30s 7200 $xtask specialize qwen-model-score --artifact $artifact --streams $streams --context 512 --stride 256 --ptx $ptx --device 0 --output $trial/$name > $name.log 2>&1
  echo "$name $?" >> exits.txt
done
date > finished.txt
