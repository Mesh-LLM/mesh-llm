#!/usr/bin/env bash
# Matched ours-vs-NInfer benchmark on Carrack GPU0. See README.md.
# usage: [REPS=7] [CONFIGS=...] [INPUTS=...] [FP8_KV_OURS=off|on] bash run-matched.sh OUT_DIR
set -euo pipefail
export GIT_PAGER=cat PAGER=cat TERM=xterm

out=${1:?usage: run-matched.sh OUT_DIR}
here=$(cd "$(dirname "$0")" && pwd)
stats=$here/stats.py
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
xtask=$R/target/release/xtask
ptx=$R/target/specialize/probes.ptx
ninfer=/home/ndizazzo/dev/oss/ninfer
serve=$ninfer/build/apps/ninfer-serve
ninfer_xtask=/home/ndizazzo/dev/mesh/mesh-llm/target/release/xtask
work=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
model=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
port=18235
REPS=${REPS:-7}
OUTPUT_TOKENS=256
CAPACITY=40960
FP8_KV_OURS=${FP8_KV_OURS:-off}
CONFIGS=${CONFIGS:-mtp0-bf16 mtp1-bf16 mtp4-bf16 mtp0-fp8 mtp1-fp8 mtp4-fp8 fastest}
INPUTS=${INPUTS:-story-128:106 pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767}
# Fastest qualified configurations, each a separate "fastest" cell.
OURS_FASTEST_ENV=${OURS_FASTEST_ENV:-MESH_SPECIALIZE_SPECULATION=mtp4}
OURS_FASTEST_LONG_ENV=${OURS_FASTEST_LONG_ENV:-MESH_SPECIALIZE_SPECULATION=off}
NINFER_FASTEST_ARGS=${NINFER_FASTEST_ARGS:---kv-dtype fp8 --spec mtp --draft-tokens 4 --lm-head-draft}
NINFER_MTP_EXTRA=${NINFER_MTP_EXTRA:-}
NINFER_BASE_ARGS="--host 127.0.0.1 --port $port --device 0 --max-context $CAPACITY --kv-capacity $CAPACITY --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --greedy --no-thinking --default-max-tokens $OUTPUT_TOKENS"

if test -f /tmp/progress.sh; then source /tmp/progress.sh; fi
declare -F prog > /dev/null || prog() { :; }

umask 022
mkdir "$out"
out=$(cd "$out" && pwd)
mkdir "$out/raw" "$out/mem"
samples=$out/samples.jsonl
: > "$samples"
for v in $(compgen -v | grep '^MESH_SPECIALIZE_' || true); do unset "$v"; done

NINFER_SERVE_ARGS="$NINFER_BASE_ARGS" bash "$here/manifest.sh" "$out"
python3 "$stats" tokens --matched "$work/matched-prompts.json" --work-dir "$work" \
  --out-dir "$out/inputs" --targets "$INPUTS" > /dev/null
sha256sum "$work/matched-prompts.json" "$work/ninfer-plan.json" "$out"/inputs/* > "$out/input-hashes.txt"
printf '%s\n' "REPS=$REPS FP8_KV_OURS=$FP8_KV_OURS CONFIGS=$CONFIGS" "INPUTS=$INPUTS" \
  "OURS_FASTEST_ENV=$OURS_FASTEST_ENV OURS_FASTEST_LONG_ENV=$OURS_FASTEST_LONG_ENV" \
  "NINFER_FASTEST_ARGS=$NINFER_FASTEST_ARGS NINFER_MTP_EXTRA=$NINFER_MTP_EXTRA" > "$out/run-config.txt"
for cfg in $CONFIGS; do
  for item in $INPUTS; do echo "$cfg,in=${item##*:}"; done
done > "$out/cells.txt"

initial_active=$(systemctl --user is-active ninfer-qwen38.service || true)
printf '%s\n' "$initial_active" > "$out/service-before.txt"
source "$work/gpu-exclusive.sh"
gpu_exclusive_begin
prev_exit_trap=
existing_trap=$(trap -p EXIT)
if test -n "$existing_trap"; then eval "set -- $existing_trap"; prev_exit_trap=$3; fi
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
cleanup() {
  local result=$? healthy=1 code=not-restored-initially-inactive
  trap - EXIT
  set +e
  stop_server
  stop_sampler
  if declare -F gpu_exclusive_end > /dev/null; then gpu_exclusive_end; fi
  if test -n "$prev_exit_trap"; then eval "$prev_exit_trap"; fi
  if test "$initial_active" = active; then
    systemctl --user start ninfer-qwen38.service
    healthy=0
    for _ in $(seq 1 120); do
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      if test "$code" = 200; then healthy=1; break; fi
      sleep 1
    done
  fi
  printf '%s %s\n' "$(systemctl --user is-active ninfer-qwen38.service)" "$code" > "$out/service-after.txt"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > "$out/processes-after.csv"
  date --iso-8601=seconds > "$out/end-time.txt"
  prog "matched cleanup service=$(cat "$out/service-after.txt") exit=$result"
  if test "$healthy" != 1; then exit 99; fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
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
    if test "$kv" = fp8; then env_list="$env_list MESH_SPECIALIZE_KV_DTYPE=fp8"; fi
  fi
  if test "$kv" = fp8 && test "$FP8_KV_OURS" != on; then
    unsupported="FP8 KV on ours disabled (FP8_KV_OURS=$FP8_KV_OURS)"
  elif test "$n" -gt 512 && ! grep -q 'SPECULATION=off' <<< "$env_list"; then
    unsupported="qwen-model-bench bounds prompts to 512 tokens and qwen-chunked-bench has no MTP"
  fi
  if test -n "$unsupported"; then
    python3 "$stats" sample-ours "${common[@]}" --kind model --report none --env "$env_list" --unsupported "$unsupported"
    return 0
  fi
  local -a bench
  if test "$n" -le 512; then
    bench=(specialize qwen-model-bench --artifact "$model" --tokens "$(cat "$out/inputs/$name.txt")"
      --output-tokens "$OUTPUT_TOKENS" --repetitions 1 --ptx "$ptx" --device 0 --output "$out/raw/$tag.json")
  else
    kind=chunked
    env_list="$env_list MESH_SPECIALIZE_STREAM_MAX_ROWS=2048"
    bench=(specialize qwen-chunked-bench --artifact "$model" --tokens-file "$out/inputs/$name.json"
      --chunk-size 2048 --output-tokens "$OUTPUT_TOKENS" --repetitions 1 --ptx "$ptx" --device 0
      --output "$out/raw/$tag.json")
  fi
  prog "start $tag"
  start_sampler "$out/mem/$tag.log"
  local rc=0
  # shellcheck disable=SC2086 # env_list is a space-separated NAME=VALUE list by design
  env $env_list CUDA_VISIBLE_DEVICES=0 systemd-run --user --scope --quiet -p MemoryMax=32G \
    timeout --kill-after=30s 1800 "$xtask" "${bench[@]}" > "$out/raw/$tag.log" 2>&1 || rc=$?
  stop_sampler
  python3 "$stats" sample-ours "${common[@]}" --kind "$kind" --report "$out/raw/$tag.json" --rc "$rc" \
    --mem-log "$out/mem/$tag.log" --env "$env_list" --expect-kv "${kv/fastest/}"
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

# NInfer: one fresh server per (config, rep); warmup request then every input once.
run_ninfer_block() {
  local cfg=$1 rep=$2 order=$3 pos=$4 tag="ninfer-$1-rep$2" extra names="" item
  extra=$(ninfer_args "$cfg")
  for item in $INPUTS; do names="$names ${item%%:*}"; done
  python3 "$stats" ninfer-plan --source "$work/ninfer-plan.json" --inputs "$out/inputs/inputs.json" \
    --names "$names" --rep "$rep" --port "$port" --out-plan "$out/raw/$tag-plan.json" --out-map "$out/raw/$tag-map.json"
  printf '%s %s %s\n' "$tag" "$NINFER_BASE_ARGS" "$extra" >> "$out/server-configs.txt"
  prog "start $tag"
  start_sampler "$out/mem/$tag.log"
  # shellcheck disable=SC2086 # extra holds server flags
  CUDA_VISIBLE_DEVICES=0 setsid "$serve" "$model" $NINFER_BASE_ARGS \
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

report_rc=0
python3 "$stats" report --jsonl "$samples" --expect-cells "$out/cells.txt" \
  --out-md "$out/report.md" --out-json "$out/report.json" > /dev/null || report_rc=$?
prog "matched report exit=$report_rc out=$out"
