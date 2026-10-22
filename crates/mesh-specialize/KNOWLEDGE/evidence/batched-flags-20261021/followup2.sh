#!/usr/bin/env bash
set -Euo pipefail
R=$(cd "$1" && pwd)
PPL=$2
R6=$3
F="$R/followup"
mkdir -p "$F"
exec >>"$F/followup.console.log" 2>&1
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
printf 'FOLLOWUP2_WAIT %s\n' "$(date --iso-8601=seconds)"
until grep -q '^BATCH_EXIT=' "$R/launch.console.log" 2>/dev/null; do sleep 30; done
printf 'BATCH_DONE %s %s\n' "$(grep '^BATCH_EXIT=' "$R/launch.console.log" | tail -1)" "$(date --iso-8601=seconds)"

nice -n 10 bash "$R6/build.sh" "$R6" &
build_pid=$!

MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
CORPUS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice/manifest.json
NINFER=/home/ndizazzo/dev/oss/ninfer
sha256sum "$PPL" "$NINFER/build/apps/ninfer-serve" "$MODEL" > "$F/hashes.txt"
(cd "$NINFER" && git rev-parse HEAD && git status --short) > "$F/ninfer-source.txt"

exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { printf 'FOLLOWUP_EXIT=98 lock\n'; exit 98; }
before=$(systemctl --user is-active ninfer-qwen38.service || true)
printf '%s\n' "$before" > "$F/service-before.txt"
if [ "$before" = active ]; then systemctl --user stop ninfer-qwen38.service; fi

for kv in bf16 fp8; do
  out="$F/ppl-$kv-c512-s256"
  rc=0
  if [ ! -f "$out/report.json" ]; then
    CUDA_VISIBLE_DEVICES=0 timeout 3600 "$PPL" "$MODEL" --corpus "$CORPUS" --context 512 --stride 256 \
      --kv-dtype "$kv" --device 0 --output "$out" > "$out.stdout" 2> "$out.stderr" || rc=$?
  fi
  printf 'PPL %s rc=%s\n' "$kv" "$rc"
done

for kv in bf16 fp8; do
  ctl="$R/run/score-$kv-verify-off"; cand="$R/run/score-$kv-verify-on"; rep="$R/run/score-$kv-verify-on-rep"
  if [ -d "$ctl" ] && [ -d "$cand" ] && [ -f "$F/ppl-$kv-c512-s256/report.json" ]; then
    python3 "$R/compare_scores.py" --control "$ctl" --candidate "$cand" --repeat "$rep" \
      --ninfer "$F/ppl-$kv-c512-s256/report.json" --output "$F/cmp-$kv-verify-ninfer64d.json" \
      > "$F/cmp-$kv.log" 2>&1
    printf 'CMP %s rc=%s verdict=%s\n' "$kv" "$?" \
      "$(python3 -c "import json;print(json.load(open('$F/cmp-$kv-verify-ninfer64d.json')).get('verdict'))" 2>/dev/null)"
  else
    printf 'CMP %s SKIPPED missing inputs\n' "$kv"
  fi
done
printf 'PPL_PHASE_DONE %s\n' "$(date --iso-8601=seconds)"

wait "$build_pid"
printf 'L6_BUILD_EXIT=%s\n' "$(cat "$R6/build.exit" 2>/dev/null || echo missing)"

l6_ok=no
if [ "$(cat "$R6/build.exit" 2>/dev/null)" = 0 ]; then
  KVS=fp8 PHASES=op,selection,identity,perf \
    PERF_CELLS="mtp4:fp8:pg19-8k:8192 mtp4:fp8:wiki-32k:32767" \
    python3 -u "$R6/batch-full.py" "$R6" > "$R6/l6.console.log" 2>&1
  l6_rc=$?
  printf 'L6_BATCH_EXIT=%s\n' "$l6_rc"
  if python3 -c "import json,sys;o=json.load(open('$R6/run/result.json'))['outcomes'];sys.exit(0 if o.get('op') and o.get('identity') else 1)"; then l6_ok=yes; fi
fi
printf 'L6_ADMITTED=%s\n' "$l6_ok"

if [ "$before" = active ]; then systemctl --user start ninfer-qwen38.service; fi
exec 9>&-

M="$R/matched"
if [ ! -d "$M" ]; then
  B="$R"
  EXTRA=""
  if [ "$l6_ok" = yes ]; then B="$R6"; EXTRA=" MESH_SPECIALIZE_KV_FP8_PROMPT_DIRECT=on"; fi
  MR="$B/src/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017"
  ALL_ON="MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_MTP_SESSION_REUSE=on MESH_SPECIALIZE_VERIFY_DOWN_ADD=on MESH_SPECIALIZE_VERIFY_FP8_SWIGLU=on"
  FAST="$ALL_ON MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_KV_FP8_VERIFY_MMA=on$EXTRA"
  printf 'MATCHED_START bundle=%s fastest=[%s] %s\n' "$B" "$FAST" "$(date --iso-8601=seconds)"
  R="$B/src" OURS_XTASK="$B/bundle/xtask" PTX="$B/bundle/probes.ptx" NINFER="$NINFER" REPS=7 FP8_KV_OURS=on \
    CONFIGS="mtp0-bf16 mtp4-bf16 mtp4-fp8 fastest" \
    INPUTS="pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767" \
    OURS_FASTEST_ENV="$FAST" OURS_FASTEST_LONG_ENV="$FAST" \
    bash "$MR/run-matched.sh" "$M"
  printf 'MATCHED_EXIT=%s\n' "$?"
fi

PPL_BD=/home/ndizazzo/dev/mesh/worktrees/ninfer-ppl-64d10fbf-build
rm -rf "$PPL_BD" /home/ndizazzo/dev/mesh/worktrees/ppl-build-64d10fbf.sh
printf 'CLEANUP ppl_build_removed=%s\n' "$(test -e "$PPL_BD" && echo no || echo yes)"
printf 'FOLLOWUP_EXIT=0 %s\n' "$(date --iso-8601=seconds)"
