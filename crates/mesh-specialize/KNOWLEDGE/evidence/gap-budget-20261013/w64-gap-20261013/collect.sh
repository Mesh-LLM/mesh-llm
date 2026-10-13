#!/usr/bin/env bash
# Gap-budget collector: NInfer d44ab584 op benches (cold after idle, then warm
# repeat) at decode T=1, verify T=5 and prefill T=512/2048(/8192), plus our
# per-op stream profiles, MTP4 phase split, timed runs and 2K/8K prefill
# kernel profiles. Qwen3.8-27B NVFP4, RTX 5090 Carrack GPU0.
#
# Usage: bash collect.sh <trial-name>
#   writes $R/target/specialize/<trial-name>/{ninfer,ours}/...
# Knobs (env):
#   STAGES="ninfer ours"   which halves to run
#   PROMPTS="pg19-512 wiki-2k pg19-8k"   STREAM_PROFILE prompts
#   IDLE_S=30              idle seconds before each cold NInfer bench
#   DEC_T=1,5  PRE_T=512,2048  NINFER_8K=1 (extra T=8192 attempt)
#   PROJ_CACHE=cold        --cache for proj benches (falls back to warm)
#   NSYS=auto|off|/path/to/nsys
#   MTP_ROUND=1            retry ninfer_qwen3_5_mtp_round_bench (failed 2026-10-09)
#   HELP_UNKNOWN=1         record --help of NInfer benches not run here
#   RUN_NINFER_SERVE=0     1 = also run run-ninfer-rebase.sh into ninfer-serve/
# Restores ninfer-qwen38.service on any exit (EXIT trap), like
# run-ninfer-rebase.sh. Exit 99 means the service did not come back healthy.
set -uo pipefail

R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
artifact=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
xtask=$R/target/release/xtask
ptx=$S/probes.ptx
ninfer_src=/home/ndizazzo/dev/oss/ninfer
nb=$ninfer_src/build/bench
svc=ninfer-qwen38.service
rebase_script=${REBASE_SCRIPT:-$R/crates/mesh-specialize/KNOWLEDGE/evidence/ninfer-d44ab584-rebase-20261004/run-ninfer-rebase.sh}

name=${1:?usage: bash collect.sh <trial-name>}
STAGES=${STAGES:-ninfer ours}
PROMPTS=${PROMPTS:-pg19-512 wiki-2k pg19-8k}
IDLE_S=${IDLE_S:-30}
DEC_T=${DEC_T:-1,5}
PRE_T=${PRE_T:-512,2048}
NINFER_8K=${NINFER_8K:-1}
PROJ_CACHE=${PROJ_CACHE:-cold}
NSYS=${NSYS:-auto}
MTP_ROUND=${MTP_ROUND:-1}
HELP_UNKNOWN=${HELP_UNKNOWN:-1}
RUN_NINFER_SERVE=${RUN_NINFER_SERVE:-0}

trial=$S/$name
umask 077
mkdir "$trial" || exit 2
cd "$trial" || exit 2
cp "$0" collect.sh
mkdir -p ninfer/cold ninfer/warm ours
: > steps.txt
date --iso-8601=seconds > start-time.txt

# ---- service bookkeeping and restore trap --------------------------------
initial_active=$(systemctl --user is-active "$svc" 2>/dev/null || true)
printf '%s\n' "$initial_active" > service-before.txt
systemctl --user show "$svc" -p MainPID -p ActiveEnterTimestamp >> service-before.txt 2>&1
prior_exit_trap=
restore() {
  local rc=$?
  trap - EXIT
  set +e
  # gpu-exclusive.sh may install its own EXIT trap; run it in a subshell so an
  # `exit` inside it cannot skip the service restore below.
  if [ -n "$prior_exit_trap" ]; then ( eval "$prior_exit_trap" ); fi
  local code=not-restored-initially-inactive
  if [ "$initial_active" = active ]; then
    if [ "$(systemctl --user is-active "$svc")" != active ]; then
      systemctl --user start "$svc"
    fi
    code=000
    for _ in $(seq 1 180); do
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      [ "$code" = 200 ] && break
      sleep 1
    done
  fi
  systemctl --user show "$svc" -p ActiveState -p MainPID -p ActiveEnterTimestamp > "$trial/service-after.txt"
  printf '%s\n' "$code" > "$trial/health-after.txt"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > "$trial/processes-after.csv" 2>&1
  date --iso-8601=seconds > "$trial/end-time.txt"
  if [ "$initial_active" = active ] && [ "$code" != 200 ]; then exit 99; fi
  exit "$rc"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

for v in $(compgen -v | grep '^MESH_SPECIALIZE_' || true); do unset "$v"; done
# shellcheck disable=SC1091
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
eval "set -- $(trap -p EXIT)"
if [ "${3:-}" != restore ]; then
  prior_exit_trap=${3:-}
  trap restore EXIT
fi
if [ "$(systemctl --user is-active "$svc" 2>/dev/null)" = active ]; then
  systemctl --user stop "$svc"
fi
export CUDA_VISIBLE_DEVICES=0
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,memory.free,pstate,clocks.gr,clocks.mem,power.draw,power.limit --format=csv > gpu-before.csv 2>&1

step() { printf '%s %s\n' "$1" "$2" >> "$trial/steps.txt"; }
gpu_state() {
  printf '%s %s ' "$(date --iso-8601=seconds)" "$1"
  nvidia-smi -i 0 --query-gpu=pstate,clocks.gr,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader 2>&1
}

# ---- NInfer op benches ---------------------------------------------------
# name|binary|args. @CACHE@ is replaced by PROJ_CACHE (retried with warm on failure).
ninfer_specs() {
  local lin_dec="--warmup 20 --repeat 200" lin_pre="--warmup 10 --repeat 50"
  echo "swiglu_a16|ninfer_nvfp4_linear_swiglu_bench|--policy a16 --t-sweep $DEC_T $lin_dec --csv-out swiglu_a16.csv"
  echo "swiglu_a4|ninfer_nvfp4_linear_swiglu_bench|--policy a4 --t-sweep $PRE_T $lin_pre --csv-out swiglu_a4.csv"
  echo "add_a16|ninfer_nvfp4_linear_add_bench|--n 5120 --k 17408 --policy a16 --t-sweep $DEC_T $lin_dec --csv-out add_a16.csv"
  echo "add_a4|ninfer_nvfp4_linear_add_bench|--n 5120 --k 17408 --policy a4 --t-sweep $PRE_T $lin_pre --csv-out add_a4.csv"
  echo "fp8add_a16|ninfer_fp8_linear_add_bench|--k 6144 --policy a16 --t-sweep $DEC_T $lin_dec --csv-out fp8add_a16.csv"
  echo "fp8add_a8|ninfer_fp8_linear_add_bench|--k 6144 --policy a8 --t-sweep $PRE_T $lin_pre --csv-out fp8add_a8.csv"
  echo "gdn_in_a16|ninfer_gdn_input_proj_bench|--format fp8 --fp8-policy a16 --tokens $DEC_T --cache @CACHE@ --execution graph $lin_dec --csv-out gdn_in_a16.csv"
  echo "gdn_in_a8|ninfer_gdn_input_proj_bench|--format fp8 --fp8-policy a8 --tokens $PRE_T --cache @CACHE@ --execution graph $lin_pre --csv-out gdn_in_a8.csv"
  echo "attn_in_a16|ninfer_attn_input_proj_bench|--format fp8 --fp8-policy a16 --tokens $DEC_T --cache @CACHE@ --execution graph $lin_dec --csv-out attn_in_a16.csv"
  echo "attn_in_a8|ninfer_attn_input_proj_bench|--format fp8 --fp8-policy a8 --tokens $PRE_T --cache @CACHE@ --execution graph $lin_pre --csv-out attn_in_a8.csv"
  echo "gating|ninfer_gdn_gating_proj_bench|--geometry 27b --weights parent --op norm --tokens $DEC_T --execution both --cache @CACHE@ $lin_dec --csv-out gating.csv"
  echo "gating_pre|ninfer_gdn_gating_proj_bench|--geometry 27b --weights parent --op norm --tokens $PRE_T --execution both --cache @CACHE@ $lin_pre --csv-out gating_pre.csv"
  echo "head|ninfer_linear_topk_bench|--profile all $lin_dec"
  echo "rmsnorm|ninfer_rmsnorm_bench|"
  if [ "$NINFER_8K" = 1 ]; then
    echo "swiglu_a4_8k|ninfer_nvfp4_linear_swiglu_bench|--policy a4 --t-sweep 8192 $lin_pre --csv-out swiglu_a4_8k.csv"
    echo "add_a4_8k|ninfer_nvfp4_linear_add_bench|--n 5120 --k 17408 --policy a4 --t-sweep 8192 $lin_pre --csv-out add_a4_8k.csv"
    echo "fp8add_a8_8k|ninfer_fp8_linear_add_bench|--k 6144 --policy a8 --t-sweep 8192 $lin_pre --csv-out fp8add_a8_8k.csv"
  fi
  if [ "$MTP_ROUND" = 1 ]; then
    echo "mtp_round|ninfer_qwen3_5_mtp_round_bench|--artifact $artifact --device 0 --warmup 5 --reps 50 --draft-tokens 4"
  fi
}

nrun() {
  local pass=$1 bname=$2 bin=$3 args=$4 rc
  local dir=$trial/ninfer/$pass argv=()
  read -ra argv <<< "${args//@CACHE@/$PROJ_CACHE}"
  gpu_state "$pass $bname" >> "$trial/ninfer/gpu-states.txt"
  printf '== %s %s: %s %s\n' "$pass" "$bname" "$bin" "${argv[*]}" >> "$trial/ninfer/exits.txt"
  ( cd "$dir" && timeout 900 "$nb/$bin" ${argv[@]+"${argv[@]}"} > "$bname.log" 2>&1 )
  rc=$?
  if [ "$rc" != 0 ] && [ "$args" != "${args//@CACHE@/}" ] && [ "$PROJ_CACHE" != warm ]; then
    echo "$pass $bname exit=$rc cache=$PROJ_CACHE; retry cache=warm" >> "$trial/ninfer/exits.txt"
    mv "$dir/$bname.log" "$dir/$bname.$PROJ_CACHE-failed.log"
    read -ra argv <<< "${args//@CACHE@/warm}"
    ( cd "$dir" && timeout 900 "$nb/$bin" "${argv[@]}" > "$bname.log" 2>&1 )
    rc=$?
  fi
  echo "$pass $bname exit=$rc" >> "$trial/ninfer/exits.txt"
}

run_ninfer() {
  ls -l "$nb" > ninfer/bench-inventory.txt 2>&1
  git -C "$ninfer_src" rev-parse HEAD > ninfer/ninfer-head.txt 2>&1
  local known=" " spec bname bin args b
  sha256sum "$nb"/ninfer_*_bench > ninfer/hashes.txt 2>&1
  while IFS='|' read -r bname bin args; do
    known="$known$bin "
    if [ ! -x "$nb/$bin" ]; then
      echo "missing $bname $bin" >> ninfer/exits.txt
      continue
    fi
    # Cold: GPU idle for IDLE_S first. Warm: immediate repeat.
    sleep "$IDLE_S"
    nrun cold "$bname" "$bin" "$args"
    nrun warm "$bname" "$bin" "$args"
  done < <(ninfer_specs)
  if [ "$HELP_UNKNOWN" = 1 ]; then
    mkdir -p ninfer/help
    for b in "$nb"/ninfer_*_bench; do
      spec=$(basename "$b")
      case "$known" in *" $spec "*) continue ;; esac
      timeout 20 "$b" --help > "ninfer/help/$spec.txt" 2>&1
      echo "$spec help exit=$?" >> ninfer/exits.txt
    done
  fi
}

# ---- our runs ------------------------------------------------------------
prepare_tokens() {
  cp "$work/tokens-pg19-512.txt" tokens-pg19-512.txt || return 3
  local item p n
  for item in wiki-2k:2048 pg19-8k:8192; do
    p=${item%%:*}; n=${item##*:}
    jq -ec --arg name "$p" --argjson n "$n" \
      '.prompts[] | select(.name == $name and .token_count == $n) | .tokens' \
      "$work/matched-prompts.json" > "tok-$p.json" || return 3
    jq -r 'map(tostring) | join(",")' "tok-$p.json" > "tokens-$p.txt" || return 3
  done
  jq -r '.[0:2048] | map(tostring) | join(",")' tok-pg19-8k.json > tokens-pg19-8k-first2k.txt || return 3
  sha256sum "$xtask" "$ptx" "$work/matched-prompts.json" tokens-*.txt > ours/hashes.txt
}

pre=()
# xrun <name> [ENV=VALUE ...] -- <xtask specialize args...>
xrun() {
  local rname=$1 envs=()
  shift
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  env ${envs[@]+"${envs[@]}"} systemd-run --user --scope --quiet --unit "gap-$rname-$(date +%s)" \
    -p MemoryMax=32G -p MemorySwapMax=0 timeout --kill-after=30s 1800 \
    ${pre[@]+"${pre[@]}"} "$xtask" specialize "$@" --ptx "$ptx" --device 0 \
    --output "$trial/ours/$rname.json" > "$trial/ours/$rname.log" 2>&1
  echo "$rname exit=$?" >> "$trial/ours/exits.txt"
}

nsys_bin() {
  case "$NSYS" in
    off) return 1 ;;
    auto) command -v nsys 2>/dev/null || { [ -x /opt/cuda/bin/nsys ] && echo /opt/cuda/bin/nsys; } || return 1 ;;
    *) [ -x "$NSYS" ] && echo "$NSYS" ;;
  esac
}

run_ours() {
  prepare_tokens || { step tokens 3; return 3; }
  local p ns
  local stream=(MESH_SPECIALIZE_EXECUTION=stream)
  for p in $PROMPTS; do
    xrun "prof-decode-$p" "${stream[@]}" MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_STREAM_PROFILE=decode -- \
      qwen-model-bench --artifact "$artifact" --tokens "$(cat "tokens-$p.txt")" --output-tokens 16 --repetitions 1
    xrun "prof-verify-$p" "${stream[@]}" MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off \
      MESH_SPECIALIZE_STREAM_PROFILE=verify -- \
      qwen-model-bench --artifact "$artifact" --tokens "$(cat "tokens-$p.txt")" --output-tokens 16 --repetitions 1
    xrun "prof-prefill-$p" "${stream[@]}" MESH_SPECIALIZE_STREAM_PROFILE=prefill -- \
      qwen-model-bench --artifact "$artifact" --tokens "$(cat "tokens-$p.txt")" --output-tokens 8 --repetitions 1
  done
  # MTP4 round split (phase_seconds) and timed plain decode/prefill, default graphs.
  xrun mtp4-pg19-512 MESH_SPECIALIZE_SPECULATION=mtp4 -- \
    qwen-model-bench --artifact "$artifact" --tokens "$(cat tokens-pg19-512.txt)" --output-tokens 256 --repetitions 2
  xrun timed-pg19-512 -- \
    qwen-model-bench --artifact "$artifact" --tokens "$(cat tokens-pg19-512.txt)" --output-tokens 64 --repetitions 2
  for p in wiki-2k pg19-8k; do
    xrun "chunk-$p" -- qwen-chunked-bench --artifact "$artifact" --tokens-file "$trial/tok-$p.json" \
      --chunk-size 2048 --output-tokens 32 --repetitions 2
  done
  # 2K and 8K prefill kernel profiles: nsys over a 1-repetition chunked run,
  # else STREAM_PROFILE=prefill on wiki-2k (above) and the first 2048 pg19-8k rows.
  if ns=$(nsys_bin); then
    echo "$ns" > ours/nsys-path.txt
    for p in wiki-2k pg19-8k; do
      pre=("$ns" profile --trace=cuda --force-overwrite=true -o "$trial/ours/nsys-prefill-$p")
      xrun "nsys-prefill-$p" -- qwen-chunked-bench --artifact "$artifact" --tokens-file "$trial/tok-$p.json" \
        --chunk-size 2048 --output-tokens 2 --repetitions 1
      pre=()
      "$ns" stats --report cuda_gpu_kern_sum --format csv --force-export=true \
        --output "$trial/ours/nsys-prefill-$p" "$trial/ours/nsys-prefill-$p.nsys-rep" > "ours/nsys-stats-$p.log" 2>&1 \
        || "$ns" stats --report gpukernsum --format csv --output "$trial/ours/nsys-prefill-$p" \
          "$trial/ours/nsys-prefill-$p.nsys-rep" >> "ours/nsys-stats-$p.log" 2>&1
      echo "nsys-stats-$p exit=$?" >> ours/exits.txt
    done
  else
    echo "nsys unavailable; STREAM_PROFILE fallback" > ours/nsys-path.txt
  fi
  # One-shot StreamForward is bounded to 2048 rows, so prof-*-pg19-8k may exit
  # nonzero; this first-2048-row profile is the always-present 8K fallback.
  xrun prof-prefill-pg19-8k-first2k "${stream[@]}" MESH_SPECIALIZE_STREAM_PROFILE=prefill -- \
    qwen-model-bench --artifact "$artifact" --tokens "$(cat tokens-pg19-8k-first2k.txt)" --output-tokens 8 --repetitions 1
  sha256sum "$xtask" "$ptx" > ours/hashes-after.txt
}

for stage in $STAGES; do
  case "$stage" in
    ninfer) run_ninfer; step ninfer $? ;;
    ours) run_ours; step ours $? ;;
    *) step "$stage" unknown ;;
  esac
done
if [ "$RUN_NINFER_SERVE" = 1 ]; then
  bash "$rebase_script" "$trial/ninfer-serve" > ninfer-serve.out 2>&1
  step ninfer-serve $?
fi
date --iso-8601=seconds > finished.txt
