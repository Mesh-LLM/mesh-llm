#!/usr/bin/env bash
# Full-coverage racecheck: one run per kernel-name family (inputs/racecheck-families.txt, which covers all 80
# kernels in the BF16+FP8 default-stack traces). Args: KV GRAPH OUT. Each family runs in its own capped unit.
set -uo pipefail
KV=${1:?kv}; GRAPH=${2:?graph}; OUT=${3:?out}
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025; B=${BUNDLE:-$RT/final-bundle-5e82392666}
mkdir -p "$OUT"; cd "$OUT"
jq -n --arg kv "$KV" --arg g "$GRAPH" '[{prompt_tokens:2049,chunk_rows:2048,capacity:40960,output_tokens:16,path:"fresh",depth:4,graph:$g,kv:$kv,stop_tokens:[],failure:"none"}]' > cases.json
FAMS=$(mktemp); cp ${RACECHECK_FAMILIES:-$RT/inputs/racecheck-families-$KV.txt} $FAMS
exec 9>/tmp/mesh-specialize-gpu0.lock; flock 9
while read -r k; do
  [[ -z $k ]] && continue
  # "family:skip:count" restricts racecheck to global process launches [skip, skip+count) for families
  # whose single-kernel racecheck exceeds the memory cap. Sanitizer launch counters count every kernel
  # launch, not only kernel-name matches; windows come from an uncapped launch dump of this case.
  lc=""; tag=$k
  if [[ $k == *:*:* ]]; then IFS=: read -r k sk cn <<< "$k"; lc="--launch-skip $sk --launch-count $cn"; tag="$k-s$sk-c$cn"
  elif [[ $k == *:* ]]; then cn=${k##*:}; k=${k%%:*}; lc="--launch-count $cn"; tag="$k-c$cn"; fi
  [[ -f $tag.done && -s $tag.coverage ]] && { cat $tag.done; continue; }
  u=rcs-$KV-$GRAPH-$(echo $tag | tr '_' '-' | tr -cd 'a-z0-9-'); start=$(date +%s)
  # A clean verdict log from this bundle in this directory is the verdict; do not re-run it.
  if [[ -f $tag.done ]] || grep -q 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' $OUT/$tag.log 2>/dev/null; then rc=0; else
  rm -rf $OUT/out-$tag $OUT/cov-$tag
  systemd-run --user --wait --collect --unit=$u -p MemoryMax=46G -p MemorySwapMax=4G -p WorkingDirectory=$OUT \
    env -i PATH=/usr/bin:/bin:/opt/cuda/bin HOME=$HOME TMPDIR=$OUT CUDA_CACHE_PATH=$OUT/cuda CUDA_VISIBLE_DEVICES=0 \
    MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_KV_DTYPE=$KV MESH_SPECIALIZE_CANONICAL_TARGET=off \
    /usr/bin/bash -c "/opt/cuda/bin/compute-sanitizer --tool racecheck --kernel-name kns=$k $lc --error-exitcode 3 $B/xtask specialize qwen-prefill-boundary-check --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens @$RT/inputs/wiki-32k.txt --ptx $B/probes.ptx --device 0 --cases $OUT/cases.json --output $OUT/out-$tag > $OUT/$tag.log 2>&1" > $OUT/$tag.unit 2>&1
  rc=$?
  # systemd-run --wait reports a SIGTERM-stopped unit as success; the sanitizer's final summary is the proof.
  grep -q 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' $OUT/$tag.log || { [[ $rc == 0 ]] && rc=5; }
  fi
  # Coverage receipt: re-run with launch dumps only (verdict ignored; dumps inflate the summary), record instrumented launches.
  if [[ $rc == 0 && ! -f $tag.coverage ]]; then
    rm -rf $OUT/cov-$tag
    systemd-run --user --wait --collect --unit=$u-cov -p MemoryMax=46G -p MemorySwapMax=4G -p WorkingDirectory=$OUT \
      env -i PATH=/usr/bin:/bin:/opt/cuda/bin HOME=$HOME TMPDIR=$OUT CUDA_CACHE_PATH=$OUT/cuda CUDA_VISIBLE_DEVICES=0 \
      MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_KV_DTYPE=$KV MESH_SPECIALIZE_CANONICAL_TARGET=off \
      /usr/bin/bash -c "/opt/cuda/bin/compute-sanitizer --tool memcheck --kernel-name kns=$k $lc --dump-kernel-launches --print-limit 0 --show-backtrace no --log-file $OUT/$tag.dump $B/xtask specialize qwen-prefill-boundary-check --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens @$RT/inputs/wiki-32k.txt --ptx $B/probes.ptx --device 0 --cases $OUT/cases.json --output $OUT/cov-$tag > /dev/null 2>&1" > /dev/null 2>&1
    awk '/^========= Launch #/{inst=($0 !~ /filtered/)} /^=========   Kernel:/{ if(inst) n[$3]++ } END{for(x in n) print x, n[x]}' $OUT/$tag.dump | sort > $tag.coverage
    rm -f $OUT/$tag.dump; rm -rf $OUT/cov-$tag
  fi
  [[ -s $tag.coverage ]] || rc=4
  peak=$(journalctl --user -u $u --no-pager -o cat | grep -o '[0-9.]*[GM] memory peak' | tail -1)
  line="RCFULL $KV/$GRAPH $tag${lc:+ [$lc]} rc=$rc cov=[$(tr '\n' ' ' < $tag.coverage 2>/dev/null)] secs=$(( $(date +%s)-start )) peak=${peak:-?} $(grep -o 'RACECHECK SUMMARY.*' $tag.log | tail -1)"
  echo "$line"; [[ $rc == 0 ]] && echo "$line" > $tag.done
done < $FAMS; rm -f $FAMS
echo "RCFULL_DONE $KV/$GRAPH"
