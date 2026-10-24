#!/usr/bin/env bash
# Matched ours-vs-NInfer benchmark on Carrack GPU0. See README.md.
# usage: [REPS=7] [CONFIGS=...] [INPUTS=...] [FP8_KV_OURS=off|on] bash run-matched.sh OUT_DIR
set -euo pipefail
export GIT_PAGER=cat PAGER=cat TERM=xterm

out=${1:?usage: run-matched.sh OUT_DIR}
here=$(cd "$(dirname "$0")" && pwd)
stats=$here/stats.py
export R=${R:-/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003}
export OURS_XTASK=${OURS_XTASK:-$R/target/release/xtask}
export PTX=${PTX:-$R/target/specialize/probes.ptx}
export NINFER=${NINFER:-/home/ndizazzo/dev/oss/ninfer}
export NINFER_XTASK=${NINFER_XTASK:-/home/ndizazzo/dev/mesh/mesh-llm/target/release/xtask}
export WORK=${WORK:-/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927}
export MODEL=${MODEL:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
xtask=$OURS_XTASK ptx=$PTX ninfer=$NINFER ninfer_xtask=$NINFER_XTASK work=$WORK model=$MODEL
serve=$ninfer/build/apps/ninfer-serve
port=18235
REPS=${REPS:-7}
OUTPUT_TOKENS=256
CAPACITY=40960
FP8_KV_OURS=${FP8_KV_OURS:-on}
CONFIGS=${CONFIGS:-mtp0-bf16 mtp1-bf16 mtp4-bf16 mtp0-fp8 mtp1-fp8 mtp4-fp8 fastest}
INPUTS=${INPUTS:-story-128:106 pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767}
# Candidate fastest profiles, not independently certified by this runner.
OURS_FASTEST_ENV=${OURS_FASTEST_ENV:-MESH_SPECIALIZE_SPECULATION=mtp4}
OURS_FASTEST_LONG_ENV=${OURS_FASTEST_LONG_ENV:-MESH_SPECIALIZE_SPECULATION=mtp4}
NINFER_FASTEST_ARGS=${NINFER_FASTEST_ARGS:---kv-dtype fp8 --spec mtp --draft-tokens 4 --lm-head-draft}
NINFER_MTP_EXTRA=${NINFER_MTP_EXTRA:-}
# Stage 3: optional ours-only env appended to plain FP8 cells (e.g. mtp4-fp8 with the qualified FP8 stack). Empty = unchanged.
OURS_FP8_EXTRA_ENV=${OURS_FP8_EXTRA_ENV:-}
# Stage 3: NInfer dev renamed --kv-capacity/--greedy/--default-max-tokens; override the whole base string.
NINFER_BASE_ARGS=${NINFER_BASE_ARGS:-"--host 127.0.0.1 --port $port --device 0 --max-context $CAPACITY --kv-capacity $CAPACITY --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --greedy --no-thinking --default-max-tokens $OUTPUT_TOKENS"}

prog() { printf '%s\n' "$*"; }
[[ $REPS =~ ^[1-9][0-9]*$ && $REPS -ge 2 ]] || exit 2
for selected in "$OURS_FASTEST_ENV" "$OURS_FASTEST_LONG_ENV"; do
  [[ " $selected " == *" MESH_SPECIALIZE_SPECULATION=mtp4 "* ]] || exit 2
done

umask 022
mkdir "$out"
out=$(cd "$out" && pwd)
mkdir "$out/raw" "$out/mem"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
# Defines cleanup before any service state can change; fd 9 stays held through EXIT.
source "$here/lifecycle.sh"
samples=$out/samples.jsonl
: > "$samples"
for v in $(compgen -v | grep '^MESH_SPECIALIZE_' || true); do unset "$v"; done

NINFER_SERVE_ARGS="$NINFER_BASE_ARGS" bash "$here/manifest.sh" "$out"
python3 "$here/artifact_binding.py" "$out"
python3 "$stats" tokens --matched "$out/frozen/matched-prompts.json" --work-dir "$work" \
  --out-dir "$out/inputs" --targets "$INPUTS" > /dev/null
sha256sum "$work/matched-prompts.json" "$work/ninfer-plan.json" "$out"/inputs/* > "$out/input-hashes.txt"
printf '%s\n' "REPS=$REPS FP8_KV_OURS=$FP8_KV_OURS CONFIGS=$CONFIGS" "INPUTS=$INPUTS" \
  "OURS_FASTEST_ENV=$OURS_FASTEST_ENV OURS_FASTEST_LONG_ENV=$OURS_FASTEST_LONG_ENV" \
  "NINFER_FASTEST_ARGS=$NINFER_FASTEST_ARGS NINFER_MTP_EXTRA=$NINFER_MTP_EXTRA" "OURS_FP8_EXTRA_ENV=$OURS_FP8_EXTRA_ENV" > "$out/run-config.txt"
for cfg in $CONFIGS; do
  for item in $INPUTS; do echo "$cfg,in=${item##*:}"; done
done > "$out/cells.txt"

isolate_gpu
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > "$out/processes-exclusive.csv"

server_pid=''
sampler_pid=''
start_sampler() {
  nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$1" 2>/dev/null &
  sampler_pid=$!
}
stop_sampler() {
  if test -n "$sampler_pid"; then kill "$sampler_pid" 2>/dev/null || true; wait "$sampler_pid" 2>/dev/null || true; fi
  sampler_pid=
}
stop_server() {
  if test -n "$server_pid"; then
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 40); do kill -0 "$server_pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
  fi
}
date --iso-8601=seconds > "$out/start-time.txt"

cfg_mode() { case $1 in fastest) echo fastest ;; *) echo "${1%%-*}" ;; esac; }
cfg_kv() { case $1 in fastest) echo fastest ;; *) echo "${1#*-}" ;; esac; }

# Ours: one fresh process per (cell, rep); --repetitions 1 so every sample is independent.
run_ours_one() {
  local cfg=$1 name=$2 n=$3 rep=$4 order=$5 pos=$6
  local mode kv tag="ours-$cfg-$name-rep$rep" kind=model spec env_list unsupported=""
  mode=$(cfg_mode "$cfg"); kv=$(cfg_kv "$cfg")
  local -a common=(--cell "$cfg,in=$n" --input-tokens "$n" --kv "$kv" --mode "$mode" --rep "$rep"
    --order "$order" --position "$pos" --out "$samples")
  case $mode in
    mtp0) spec=off ;; mtp1) spec=mtp1 ;; mtp4) spec=mtp4 ;; fastest) spec=fastest ;;
    *) echo "unknown mode $mode" >&2; return 2 ;;
  esac
  if test "$spec" = fastest; then
    if test "$n" -le 512; then env_list=$OURS_FASTEST_ENV; else env_list=$OURS_FASTEST_LONG_ENV; fi
  else
    env_list="MESH_SPECIALIZE_SPECULATION=$spec"
    if test "$kv" = fp8; then env_list="$env_list MESH_SPECIALIZE_KV_DTYPE=fp8${OURS_FP8_EXTRA_ENV:+ $OURS_FP8_EXTRA_ENV}"; fi
  fi
  if test "$kv" = fp8 && test "$FP8_KV_OURS" != on; then
    unsupported="FP8 KV on ours disabled (FP8_KV_OURS=$FP8_KV_OURS)"
  fi
  if test -n "$unsupported"; then
    python3 "$stats" sample-ours "${common[@]}" --kind model --report none --env "$env_list" --unsupported "$unsupported" \
      --inputs "$out/inputs/inputs.json" --input-name "$name"
    return 0
  fi
  # qwen-model-bench chunks prompts above 2048 rows (up to 32767) for plain and MTP decode.
  local -a bench=(specialize qwen-model-bench --artifact "$model" --tokens "@$out/inputs/$name.txt"
    --output-tokens "$OUTPUT_TOKENS" --repetitions 1 --ptx "$ptx" --device 0 --output "$out/raw/$tag.json"
    --capacity "$CAPACITY")
  prog "start $tag"
  start_sampler "$out/mem/$tag.log"
  local rc=0
  # shellcheck disable=SC2086 # env_list is a space-separated NAME=VALUE list by design
  env $env_list CUDA_VISIBLE_DEVICES=0 setsid \
    timeout --kill-after=30s 1800 "$xtask" "${bench[@]}" > "$out/raw/$tag.log" 2>&1 &
  ours_pid=$!
  wait "$ours_pid" || rc=$?
  ours_pid=
  stop_sampler
  python3 "$stats" sample-ours "${common[@]}" --kind "$kind" --report "$out/raw/$tag.json" --rc "$rc" \
    --mem-log "$out/mem/$tag.log" --env "$env_list" --expect-kv "${kv/fastest/}" --expect-capacity "$CAPACITY" \
    --inputs "$out/inputs/inputs.json" --input-name "$name"
  prog "done $tag exit=$rc"
}

run_ours_block() {
  local cfg=$1 rep=$2 order=$3 pos=$4 item
  for item in $INPUTS; do run_ours_one "$cfg" "${item%%:*}" "${item##*:}" "$rep" "$order" "$pos"; done
}

ninfer_args() {
  local mode kv
  mode=$(cfg_mode "$1"); kv=$(cfg_kv "$1")
  case $mode in
    fastest) echo "$NINFER_FASTEST_ARGS" ;;
    mtp0) echo "--kv-dtype $kv" ;;
    mtp1) echo "--kv-dtype $kv --spec mtp --draft-tokens 1 $NINFER_MTP_EXTRA" ;;
    mtp4) echo "--kv-dtype $kv --spec mtp --draft-tokens 4 $NINFER_MTP_EXTRA" ;;
    *) echo "unknown mode $mode" >&2; return 2 ;;
  esac
}

# Fresh process for every cell, just as on ours. Startup is outside request metrics.
run_ninfer_one() {
  local cfg=$1 rep=$2 order=$3 pos=$4 name=$5 tag="ninfer-$1-$5-rep$2" extra
  extra=$(ninfer_args "$cfg")
  python3 "$stats" ninfer-plan --source "$out/frozen/ninfer-plan.json" --inputs "$out/inputs/inputs.json" \
    --names "$name" --mode "$(cfg_mode "$cfg")" --rep "$rep" --port "$port" \
    --out-plan "$out/raw/$tag-plan.json" --out-map "$out/raw/$tag-map.json"
  printf '%s %s %s\n' "$tag" "$NINFER_BASE_ARGS" "$extra" >> "$out/server-configs.txt"
  prog "start $tag"
  start_sampler "$out/mem/$tag.log"
  # shellcheck disable=SC2086 # extra holds server flags
  CUDA_VISIBLE_DEVICES=0 "$serve" "$model" $NINFER_BASE_ARGS \
    --chat-template "$out/frozen/chat_template.jinja" \
    --request-log-jsonl "$out/raw/$tag-requests.jsonl" --api-key "$NINFER_TRIAL_KEY" $extra \
    > "$out/raw/$tag-server.log" 2>&1 &
  server_pid=$!
  local ok=0 rc=0
  for _ in $(seq 1 300); do
    kill -0 "$server_pid" 2>/dev/null || break
    if test "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "http://127.0.0.1:$port/health")" = 200; then ok=1; break; fi
    sleep 1
  done
  if test "$ok" = 1; then
    timeout 3600 "$ninfer_xtask" specialize baseline --plan "$out/raw/$tag-plan.json" --output "$out/raw/$tag" \
      > "$out/raw/$tag-runner.log" 2>&1 || rc=$?
  else
    rc=97
  fi
  stop_server
  stop_sampler
  python3 "$stats" sample-ninfer --kv "$(cfg_kv "$cfg")" --mode "$(cfg_mode "$cfg")" --rep "$rep" --order "$order" \
    --position "$pos" --out "$samples" --rc "$rc" --mem-log "$out/mem/$tag.log" --env "$extra" \
    --out-dir "$out/raw/$tag" --request-log "$out/raw/$tag-requests.jsonl" --map "$out/raw/$tag-map.json" \
    --cell-prefix "$cfg"
  prog "done $tag exit=$rc"
}

run_ninfer_block() {
  local cfg=$1 rep=$2 order=$3 pos=$4 item
  for item in $INPUTS; do run_ninfer_one "$cfg" "$rep" "$order" "$pos" "${item%%:*}"; done
}

NINFER_TRIAL_KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
export NINFER_TRIAL_KEY
read -r -a config_list <<< "$CONFIGS"
for rep in $(seq 1 "$REPS"); do
  # Odd reps: ours first (AB); even reps: NInfer first (BA). Config order also reverses.
  if test $((rep % 2)) = 1; then order=AB; cfgs=("${config_list[@]}")
  else order=BA; mapfile -t cfgs < <(printf '%s\n' "${config_list[@]}" | tac); fi
  for cfg in "${cfgs[@]}"; do
    if test "$order" = AB; then
      run_ours_block "$cfg" "$rep" "$order" 0
      run_ninfer_block "$cfg" "$rep" "$order" 1
    else
      run_ninfer_block "$cfg" "$rep" "$order" 0
      run_ours_block "$cfg" "$rep" "$order" 1
    fi
  done
  prog "matched rep $rep/$REPS complete"
done

python3 "$here/artifact_binding.py" "$out" --check
bash "$here/report.sh" "$out" "$REPS"
