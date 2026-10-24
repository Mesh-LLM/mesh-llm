#!/usr/bin/env bash
# chain2.sh ROOT: stage-3 Phase 2 qualification on Carrack GPU0, one GPU-lock session. Fail-soft; CHAIN2 lines.
# ROOT/src = integ checkout, ROOT/bundle = build.sh output, ROOT/{flags.json,iso-specs.txt,batch-full.py,iso.py,
# compare_scores.py,stats.py,report_gate*.py,prompt_contract.py}, ROOT/ninfer = NInfer dev ppl refs.
set -uo pipefail
R=$(cd "$1" && pwd)
ROOT=$R
export PATH="/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin"
exec >>"$R/chain2.console.log" 2>&1
A=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
X="$R/bundle/xtask"; P="$R/bundle/probes.ptx"
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
printf 'CHAIN2 start %s\n' "$(date --iso-8601=seconds)"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$R/services-before.txt"
docker ps -a --format '{{.Names}} {{.Status}}' > "$R/containers-before.txt"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo 'CHAIN2 lock-timeout'; exit 98; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -ge 30000 ] || { printf 'CHAIN2 gpu-busy free_mib=%s\n' "$free"; nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader; exit 97; }
mkdir -p "$R/run"
STAGES=${STAGES:-ptxas,batch,iso,profile,select,matched}
on() { case ",$STAGES," in *",$1,"*) return 0;; esac; return 1; }
printf 'CHAIN2 stages=%s\n' "$STAGES"

# 1) ptxas resources for every entry
if on ptxas; then timeout 1200 ptxas -arch=sm_120a -v -o /dev/null "$P" > "$R/ptxas.txt" 2>&1
printf 'CHAIN2 ptxas rc=%s errors=%s\n' "$?" "$(grep -c -i ' error' "$R/ptxas.txt")"; fi

# 2) op, selection, identity, quality (lock held; batch-full does not take it)
if on batch; then rc=0; PHASES=op,selection,identity,quality python3 -u "$R/batch-full.py" "$R" > "$R/batch.console.log" 2>&1 || rc=$?
printf 'CHAIN2 batch rc=%s\n' "$rc"; fi

# 3) per-flag 7-pair timing
on iso && while read -r name kv prompt ntok arms; do
  case "$name" in ''|'#'*) continue;; esac
  rc=0; python3 -u "$R/iso.py" "$R" "$name" "$kv" "$prompt" "$ntok" $arms >> "$R/iso.console.log" 2>&1 || rc=$?
  printf 'CHAIN2 iso-%s rc=%s\n' "$name" "$rc"
done < "$R/iso-specs.txt"

# 4) all-flags prefill profiles (speculation off) and round tables (verify/decode, graphs off)
if on profile; then ALL_FP8="$(cat "$R/all-flags-fp8.env")"; ALL_BF16="$(cat "$R/all-flags-bf16.env")"
for kv in fp8 bf16; do for prompt in pg19-8k wiki-32k; do
  extra=$ALL_BF16; [ $kv = fp8 ] && extra=$ALL_FP8
  rc=0
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 $extra MESH_SPECIALIZE_KV_DTYPE=$kv MESH_SPECIALIZE_SPECULATION=off \
    MESH_SPECIALIZE_STREAM_PROFILE=prefill MESH_SPECIALIZE_PROFILE_MAX_LAUNCHES=262144 \
    timeout 3600 "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$R/run/$prompt.txt" --output-tokens 2 \
    --repetitions 1 --ptx "$P" --device 0 --output "$R/run/profile-all-$kv-$prompt.json" --capacity 40960 \
    > "$R/run/profile-all-$kv-$prompt.log" 2>&1 || rc=$?
  printf 'CHAIN2 profile-prefill-%s-%s rc=%s\n' "$kv" "$prompt" "$rc"
done; done
for prompt in pg19-8k wiki-32k; do
  rc=0
  env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 $ALL_FP8 MESH_SPECIALIZE_KV_DTYPE=fp8 \
    timeout 3600 /usr/bin/nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$R/run/ours-round-$prompt" "$X" specialize qwen-model-bench --artifact "$A" --tokens "@$R/run/$prompt.txt" \
    --output-tokens 256 --repetitions 1 --ptx "$P" --device 0 --output "$R/run/ours-round-$prompt.json" --capacity 40960 \
    > "$R/run/ours-round-$prompt.log" 2>&1 || rc=$?
  printf 'CHAIN2 profile-round-%s rc=%s\n' "$prompt" "$rc"
done; fi
exec 9>&-

# 4b) qualified set from op/selection/identity/quality + iso; drives both final matched runs
on select || { exec 9>&-; printf 'CHAIN2_EXIT %s\n' "$(date --iso-8601=seconds)"; exit 0; }
rc=0; python3 -u "$R/qualify.py" "$R" ${QUAL_ROOTS:-} > "$R/qualify.console.log" 2>&1 || rc=$?
printf 'CHAIN2 select rc=%s qualified=%s\n' "$rc" "$(grep -o 'SELECT_DONE [0-9]*' "$R/qualify.console.log")"
[ "$rc" = 0 ] || { echo 'CHAIN2 select-failed: matched runs skipped'; printf 'CHAIN2_EXIT %s\n' "$(date --iso-8601=seconds)"; exit 3; }

# 5) final matched run vs NInfer dev (runner takes the lock). mtp4-fp8 runs twice: defaults and qualified (user-timeout decision: both)
MR="$R/runner"
NBASE="--host 127.0.0.1 --port 18235 --device 0 --max-context 40960 --context-capacity auto --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --temperature 0 --no-thinking --max-tokens 256"
FAST="$(cat "$R/fastest-final.env")"
rc=0
R="$R/src" OURS_XTASK="$X" PTX="$P" NINFER="$NI" NINFER_XTASK="$X" EXPECTED_NINFER_HEAD=$(git -C "$NI" rev-parse HEAD) \
  NINFER_BASE_ARGS="$NBASE" NINFER_FASTEST_ARGS="--kv-dtype fp8 --spec mtp --draft-tokens 4 --proposal-head optimized" \
  REPS=7 FP8_KV_OURS=on CONFIGS="mtp4-fp8 fastest" INPUTS="pg19-8k:8192 wiki-32k:32767" \
  OURS_FASTEST_ENV="$FAST" OURS_FASTEST_LONG_ENV="$FAST" \
  bash "$MR/run-matched.sh" "$ROOT/matched" > "$ROOT/matched.console.log" 2>&1 || rc=$?
printf 'CHAIN2 matched rc=%s %s\n' "$rc" "$(date --iso-8601=seconds)"
# 6) mtp4-fp8 with the qualified FP8 stack on ours only (NInfer unchanged); separate dir so the gate and history stay comparable
rc=0
R="$R/src" OURS_XTASK="$X" PTX="$P" NINFER="$NI" NINFER_XTASK="$X" EXPECTED_NINFER_HEAD=$(git -C "$NI" rev-parse HEAD) \
  NINFER_BASE_ARGS="$NBASE" NINFER_FASTEST_ARGS="--kv-dtype fp8 --spec mtp --draft-tokens 4 --proposal-head optimized" \
  REPS=7 FP8_KV_OURS=on CONFIGS="mtp4-fp8" INPUTS="pg19-8k:8192 wiki-32k:32767" \
  OURS_FASTEST_ENV="$FAST" OURS_FASTEST_LONG_ENV="$FAST" OURS_FP8_EXTRA_ENV="$(cat "$ROOT/qualified-fp8-extra-final.env")" \
  bash "$MR/run-matched.sh" "$ROOT/matched-qualified" > "$ROOT/matched-qualified.console.log" 2>&1 || rc=$?
printf 'CHAIN2 matched-qualified rc=%s %s\n' "$rc" "$(date --iso-8601=seconds)"
printf 'CHAIN2_EXIT %s\n' "$(date --iso-8601=seconds)"
