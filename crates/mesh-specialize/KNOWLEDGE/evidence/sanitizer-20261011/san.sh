#!/usr/bin/env bash
# compute-sanitizer matrix (Carrack only): cases x env switches x tools.
#
# usage: [TOOLS=...] [CASES=...] [SWITCHES=...] bash san.sh TRIAL_NAME
#   TOOLS     memcheck synccheck racecheck initcheck plain   (default: memcheck synccheck racecheck)
#   CASES     decode-nograph decode-graph mtp4-pg19 mtp4-pg19-nograph prefill-pg19 chunk-wiki2k
#             (default: all except mtp4-pg19-nograph)
#   SWITCHES  space-separated entries; each is `default`, `all`, `KEY=VAL[,KEY=VAL]` or
#             `label:KEY=VAL[,KEY=VAL]`. KEY gets a MESH_SPECIALIZE_ prefix when missing;
#             a bare KEY means KEY=on. `all` expands to SWITCHES_ALL. (default: default)
#   OUT=16 output tokens for decode/mtp4; REGEX / REGEX_EXCLUDE kernel-name filters;
#   RACE_COUNT=4 RACE_SKIP=0 (racecheck --launch-count/--launch-skip); SAN_EXTRA extra
#   sanitizer options; BASE_ENV extra env for every run; MEM=48G; TIMEOUT=5400; DRY_RUN=1
#   prints commands into a temp trial without touching the GPU or units.
#
# Results: TRIAL/summary.tsv (one row per run), exits.txt, NAME.{log,json,env,cmd}.
# The EXIT trap chains gpu-exclusive's restore, then starts ninfer-qwen38 again if it
# was active before the trial and is not active now. Never starts an initially inactive unit.
# Sourced (exit11-repro.sh) it only defines the helpers.
set -u

R=${R:-/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003}
work=${WORK:-/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927}
xtask=${XTASK:-$R/target/release/xtask}
ptx=${PTX:-$R/target/specialize/probes.ptx}
artifact=${ARTIFACT:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
sanitizer=${SANITIZER:-/opt/cuda/bin/compute-sanitizer}
qwen_unit=ninfer-qwen38.service
qwen_health=http://127.0.0.1:1235/health
OUT=${OUT:-16}
SWITCHES_ALL=${SWITCHES_ALL:-"default DEVICE_POOL=on MTP_SESSION_WORKSPACE=on MTP_DEVICE_ROUND=on GDN_FUSED_RECORD=on KV_FP8_DIRECT=on DECODE_CODEGEN=v2 DECODE_NORM=fused"}
san_script=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")

trial=""
qwen_initial=unknown
san_prior_exit=""
CMD=()
CASE_ENV=()
SW_ENV=()
SW_LABEL=default
SAN_PRE=()

san_tokens() {
  if [ -n "${DRY_RUN:-}" ] && [ ! -f "$work/tokens-$1.txt" ]; then echo "<tokens-$1>"; return; fi
  cat "$work/tokens-$1.txt"
}

san_bench() { # prompt output_tokens -> CMD
  CMD=("$xtask" specialize qwen-model-bench --artifact "$artifact" --tokens "$(san_tokens "$1")"
    --output-tokens "$2" --repetitions 1 --ptx "$ptx" --device 0)
}

san_prepare_wiki() { # -> $trial/wiki-2k.json (JSON array of 2048 ids)
  if [ -f "$work/tokens-wiki-2k.txt" ]; then
    printf '[%s]\n' "$(tr -d ' \n' < "$work/tokens-wiki-2k.txt")" > wiki-2k.json
  elif [ -f "$work/matched-prompts.json" ]; then
    jq -ec '.prompts[] | select(.name == "wiki-2k" and .token_count == 2048) | .tokens' \
      "$work/matched-prompts.json" > wiki-2k.json
  fi
  jq -e 'type == "array" and length == 2048' wiki-2k.json > /dev/null 2>&1 || {
    echo "san: wiki-2k.json unavailable; chunk-wiki2k will be skipped" >&2
    rm -f wiki-2k.json
  }
}

san_case() { # case -> CASE_ENV, CMD; returns 1 when the case cannot run
  CASE_ENV=()
  case $1 in
    decode-nograph) CASE_ENV=(MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_DECODE_GRAPH=off); san_bench pg19-512 "$OUT" ;;
    decode-graph) CASE_ENV=(MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_DECODE_GRAPH=on); san_bench pg19-512 "$OUT" ;;
    mtp4-pg19) CASE_ENV=(MESH_SPECIALIZE_SPECULATION=mtp4); san_bench pg19-512 "$OUT" ;;
    mtp4-pg19-nograph)
      CASE_ENV=(MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off)
      san_bench pg19-512 "$OUT" ;;
    prefill-pg19) CASE_ENV=(MESH_SPECIALIZE_SPECULATION=off); san_bench pg19-512 2 ;;
    chunk-wiki2k)
      [ -f "$trial/wiki-2k.json" ] || [ -n "${DRY_RUN:-}" ] || return 1
      CASE_ENV=(MESH_SPECIALIZE_STREAM_MAX_ROWS=2048)
      CMD=("$xtask" specialize qwen-chunked-bench --artifact "$artifact" --tokens-file "$trial/wiki-2k.json"
        --chunk-size 2048 --output-tokens 2 --repetitions 1 --ptx "$ptx" --device 0) ;;
    *) echo "san: unknown case $1" >&2; return 1 ;;
  esac
}

san_switch_env() { # entry -> SW_LABEL, SW_ENV
  local entry=$1 body item key val items
  SW_ENV=()
  if [ "$entry" = default ]; then SW_LABEL=default; return; fi
  if [[ $entry == *:* ]]; then
    SW_LABEL=${entry%%:*}; body=${entry#*:}
  else
    body=$entry; SW_LABEL=$(printf '%s' "$entry" | tr -c 'A-Za-z0-9' '_' | tr 'A-Z' 'a-z')
  fi
  IFS=',' read -r -a items <<< "$body"
  for item in "${items[@]}"; do
    [ -n "$item" ] || continue
    key=${item%%=*}
    if [[ $item == *=* ]]; then val=${item#*=}; else val=on; fi
    [[ $key == MESH_SPECIALIZE_* ]] || key=MESH_SPECIALIZE_$key
    SW_ENV+=("$key=$val")
  done
}

san_switch_list() {
  local s
  for s in ${SWITCHES:-default}; do
    if [ "$s" = all ]; then echo $SWITCHES_ALL; else echo "$s"; fi
  done
}

san_pre() { # tool -> SAN_PRE
  local tool=$1 extra
  SAN_PRE=()
  case $tool in
    plain) return 0 ;;
    memcheck|synccheck|racecheck|initcheck) ;;
    *) echo "san: unknown tool $tool" >&2; return 2 ;;
  esac
  SAN_PRE=("$sanitizer" --tool "$tool" --error-exitcode 97)
  [ -n "${REGEX:-}" ] && SAN_PRE+=(--kernel-name "regex=$REGEX")
  [ -n "${REGEX_EXCLUDE:-}" ] && SAN_PRE+=(--kernel-name-exclude "regex=$REGEX_EXCLUDE")
  [ "$tool" = racecheck ] && SAN_PRE+=(--racecheck-num-workers 1 --racecheck-memcpy-async no
    --launch-count "${RACE_COUNT:-4}" --launch-skip "${RACE_SKIP:-0}")
  if [ -n "${SAN_EXTRA:-}" ]; then read -r -a extra <<< "$SAN_EXTRA"; SAN_PRE+=("${extra[@]}"); fi
  return 0
}

san_summarize() { # name tool rc seconds
  local name=$1 tool=$2 rc=$3 secs=$4 log=$1.log summary errors target verdict detail
  summary=$(grep -aE '^========= (ERROR|RACECHECK) SUMMARY' "$log" 2>/dev/null | tail -1 | sed -E 's/^========= //')
  errors=$(printf '%s' "$summary" | sed -nE 's/.*ERROR SUMMARY: ([0-9]+) error.*/\1/p; s/.*\(([0-9]+) errors?, ([0-9]+) warnings?\).*/\1+\2w/p')
  target=no
  grep -aq 'Target application returned an error' "$log" 2>/dev/null && target=yes
  case $rc in
    0) verdict=clean ;;
    97) verdict='sanitizer-reported' ;;
    1) verdict='app-error' ;;
    11) verdict='exit-11' ;;
    124) verdict=timeout ;;
    137) verdict=killed ;;
    *) if [ "$rc" -gt 128 ]; then verdict=signal-$((rc - 128)); else verdict=other; fi ;;
  esac
  detail=$(grep -aE '^Error|error:|panicked|must be|segfault|CUDA_ERROR' "$log" 2>/dev/null | grep -av '^=========' | tail -1 | tr '\t' ' ' | cut -c1-160)
  [ -f "$trial/summary.tsv" ] || printf 'name\ttool\texit\tverdict\terrors\tsummary\ttarget_error\tseconds\tdetail\n' > "$trial/summary.tsv"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$tool" "$rc" "$verdict" "${errors:--}" \
    "${summary:--}" "$target" "$secs" "${detail:--}" >> "$trial/summary.tsv"
}

san_run() { # name tool; uses CMD, CASE_ENV, SW_ENV, BASE_ENV, RUN_ENV, WRAP
  local name=$1 tool=$2 rc t0 t1 envs wrap=()
  san_pre "$tool" || return 0
  # WRAP: command prefix outside the sanitizer; {name} becomes the run name.
  [ -n "${WRAP:-}" ] && read -r -a wrap <<< "${WRAP//\{name\}/$name}"
  SAN_PRE=(${wrap[@]+"${wrap[@]}"} ${SAN_PRE[@]+"${SAN_PRE[@]}"})
  local base=() runenv=()
  read -r -a base <<< "${BASE_ENV:-}"
  read -r -a runenv <<< "${RUN_ENV:-}"
  envs=(${base[@]+"${base[@]}"} ${CASE_ENV[@]+"${CASE_ENV[@]}"} ${SW_ENV[@]+"${SW_ENV[@]}"} ${runenv[@]+"${runenv[@]}"})
  printf '%s\n' ${envs[@]+"${envs[@]}"} > "$name.env"
  { printf '%q ' ${SAN_PRE[@]+"${SAN_PRE[@]}"} "${CMD[@]}" --output "$trial/$name.json"; echo; } > "$name.cmd"
  if [ -n "${DRY_RUN:-}" ]; then
    echo "== $name"; cat "$name.env"; cut -c1-400 "$name.cmd"
    echo "$name dry" >> exits.txt
    return 0
  fi
  t0=$(date +%s)
  env ${envs[@]+"${envs[@]}"} systemd-run --user --scope --quiet --unit "san-${name//[^A-Za-z0-9_-]/_}-$t0" \
    -p MemoryMax="${MEM:-48G}" -p MemorySwapMax=0 \
    timeout --kill-after=30s "${TIMEOUT:-5400}" ${SAN_PRE[@]+"${SAN_PRE[@]}"} "${CMD[@]}" --output "$trial/$name.json" \
    > "$name.log" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "$name $rc" >> exits.txt
  san_summarize "$name" "$tool" "$rc" "$((t1 - t0))"
  if declare -F san_post_hook > /dev/null; then san_post_hook "$name" "$t0" "$rc"; fi
  return 0
}

san_restore_qwen() {
  [ -z "${DRY_RUN:-}" ] || return 0
  [ "$qwen_initial" = active ] || return 0
  systemctl --user is-active --quiet "$qwen_unit" || systemctl --user start "$qwen_unit"
  local i
  for i in $(seq 1 60); do
    curl -fsS --max-time 5 "$qwen_health" > /dev/null 2>&1 && break
    sleep 5
  done
  echo "$qwen_unit initial=$qwen_initial after=$(systemctl --user is-active "$qwen_unit") health_attempts=$i" \
    > "$trial/qwen-restored.txt"
}

san_on_exit() {
  local rc=$?
  trap - EXIT
  # Prior handler (gpu-exclusive restore) runs in a subshell so an `exit` inside it
  # cannot skip the ninfer-qwen38 restore below.
  if [ -n "$san_prior_exit" ]; then ( (exit "$rc"); eval "$san_prior_exit" ); fi
  san_restore_qwen
  date -Is > "$trial/end-time-san.txt" 2>/dev/null
  exit "$rc"
}

san_install_trap() {
  local t parts=()
  t=$(trap -p EXIT)
  # `trap -p` prints: trap -- 'COMMAND' EXIT
  if [ -n "$t" ]; then eval "parts=($t)"; san_prior_exit=${parts[2]}; fi
  trap san_on_exit EXIT
  [ -n "$(trap -p INT)" ] || trap 'exit 130' INT
  [ -n "$(trap -p TERM)" ] || trap 'exit 143' TERM
}

san_setup() { # trial_name
  local f v
  umask 077
  if [ -n "${DRY_RUN:-}" ]; then
    trial=$(mktemp -d "${TMPDIR:-/tmp}/san-dry-$1.XXXXXX")
  else
    trial=$R/target/specialize/$1
    for f in "$xtask" "$ptx" "$artifact" "$sanitizer" "$work/tokens-pg19-512.txt" "$work/gpu-exclusive.sh"; do
      [ -e "$f" ] || { echo "san: missing $f" >&2; exit 2; }
    done
    mkdir "$trial" || exit 2
  fi
  cd "$trial" || exit 2
  echo "trial=$trial"
  san_prepare_wiki
  [ -n "${DRY_RUN:-}" ] && return 0
  sha256sum "$xtask" "$ptx" "$work/tokens-pg19-512.txt" "$san_script" "$0" wiki-2k.json > hashes.txt 2>/dev/null
  "$sanitizer" --version > sanitizer-version.txt 2>&1
  nvidia-smi -i 0 --query-gpu=uuid,name,driver_version,memory.used,pstate --format=csv > gpu-before.csv 2>&1
  { echo "core_pattern=$(cat /proc/sys/kernel/core_pattern)"; echo "ulimit_c=$(ulimit -c)"; } > core-setup.txt
  for v in $(env | grep -o '^MESH_SPECIALIZE_[A-Z0-9_]*'); do unset "$v"; done
  qwen_initial=$(systemctl --user is-active "$qwen_unit" 2>/dev/null)
  echo "$qwen_unit $qwen_initial" > qwen-initial.txt
  # shellcheck disable=SC1091
  source "$work/gpu-exclusive.sh"
  gpu_exclusive_begin
  san_install_trap
  date -Is > start-time-san.txt
}

san_finish() {
  [ -n "${DRY_RUN:-}" ] && { echo "dry trial: $trial"; return 0; }
  sha256sum "$xtask" "$ptx" > hashes-after.txt
  date -Is > finished.txt
  column -t -s $'\t' summary.tsv 2>/dev/null || cat summary.tsv
}

san_main() {
  local c tool sw
  san_setup "${1:?usage: san.sh TRIAL_NAME}"
  for sw in $(san_switch_list); do
    san_switch_env "$sw"
    for c in ${CASES:-decode-nograph decode-graph mtp4-pg19 prefill-pg19 chunk-wiki2k}; do
      san_case "$c" || { echo "$c-$SW_LABEL skipped" >> exits.txt; continue; }
      for tool in ${TOOLS:-memcheck synccheck racecheck}; do
        san_run "$c-$SW_LABEL-$tool" "$tool"
      done
    done
  done
  san_finish
}

if [ "${BASH_SOURCE[0]}" = "$0" ] && [ -z "${SAN_LIB:-}" ]; then
  san_main "$@"
fi
