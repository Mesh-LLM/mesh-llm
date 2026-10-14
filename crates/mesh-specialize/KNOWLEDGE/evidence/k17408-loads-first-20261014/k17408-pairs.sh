#!/usr/bin/env bash
set -euo pipefail
umask 077
R=/home/ndizazzo/dev/mesh/worktrees/residual-operator-build-20261014.okOkiL
out=$R/pairs-a
[[ -d $R && ! -e $out && ! -L $out ]] || exit 2
mkdir "$out"
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
child_pid=
group_receipt=
lock_held=false
scopes=()
export PYTHONDONTWRITEBYTECODE=1

evidence() { python3 "$R/k17408-tools/k17408-evidence.py" "$1"; }
stop_owned_group() {
  local group attempt
  if [[ -z $child_pid ]]; then return 0; fi
  while [[ ! -s $group_receipt ]] && kill -0 "$child_pid" 2>/dev/null; do sleep 0.01; done
  if [[ -s $group_receipt ]]; then
    group=$(< "$group_receipt")
    kill -TERM -- "-$group" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      if ! kill -0 -- "-$group" 2>/dev/null; then break; fi
      sleep 1
    done
    if kill -0 -- "-$group" 2>/dev/null; then kill -KILL -- "-$group" 2>/dev/null || true; fi
    wait "$child_pid" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      if ! kill -0 -- "-$group" 2>/dev/null; then return 0; fi
      sleep 1
    done
    return 1
  fi
  wait "$child_pid" 2>/dev/null || true
  return 0
}

cleanup() {
  local rc=$? stopped=true restored=true code=000 index attempt state
  trap - EXIT; trap '' INT TERM; set +e
  for scope in "${scopes[@]}"; do systemctl --user stop "$scope" >> "$out/services.log" 2>&1 || true; done
  stop_owned_group || stopped=false
  child_pid=
  if [[ $lock_held == true && $stopped == true ]]; then
    for index in "${!initial[@]}"; do
      if [[ ${initial[$index]} == active ]]; then
        systemctl --user start "${units[$index]}" >> "$out/services.log" 2>&1 || restored=false
      fi
    done
    for ((attempt=0; attempt<120; attempt++)); do
      code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      if [[ $code == 200 ]]; then break; fi
      sleep 1
    done
    if [[ ${initial[0]:-} == active && $code != 200 ]]; then restored=false; fi
    for index in "${!initial[@]}"; do
      state=$(systemctl --user is-active "${units[$index]}")
      if [[ $state != "${initial[$index]}" ]]; then restored=false; fi
      printf '%s %s\n' "${units[$index]}" "$state" >> "$out/services-after.txt"
    done
  fi
  if [[ $stopped != true ]]; then restored=false; fi
  if [[ $restored != true ]]; then rc=99; fi
  jq -n --argjson rc "$rc" --argjson restored "$restored" --argjson stopped "$stopped" --arg health "$code" --argjson before "$(jq -c . "$out/services-before.json" 2>/dev/null || printf '{}')" \
    '{rc:$rc,restored:$restored,owned_processes_stopped:$stopped,health_http:($health|tonumber),services_before:$before}' > "$out/cleanup.json"
  evidence final > "$out/final-check.log" 2>&1 || rc=99
  if [[ $(jq -r .overall "$out/result.json") == FAIL && $rc == 0 ]]; then rc=1; fi
  jq -n --argjson rc "$rc" --argjson restored "$restored" --arg health "$code" \
    '{rc:$rc,exit_code:$rc,restored:$restored,health_http:($health|tonumber)}' > "$out/task-exit.json"
  printf 'Quality task finished rc=%s health=%s restored=%s\n' "$rc" "$code" "$restored"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || exit 2
lock_held=true
evidence init
for unit in "${units[@]}"; do
  state_rc=0; state=$(systemctl --user is-active "$unit") || state_rc=$?
  case "$state:$state_rc" in active:0|inactive:3|failed:3) initial+=("$state");; *) exit 2;; esac
done
jq -n --arg ninfer "${initial[0]}" --arg comfy "${initial[1]}" '{"ninfer-qwen38.service":$ninfer,"battlecity-comfy.service":$comfy}' > "$out/services-before.json"
for index in "${!units[@]}"; do
  if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}" >> "$out/services.log" 2>&1; fi
done
for ((attempt=0; attempt<30; attempt++)); do
  nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$out/gpu0-compute-apps.txt"
  if [[ ! -s $out/gpu0-compute-apps.txt ]]; then break; fi
  sleep 1
done
[[ ! -s $out/gpu0-compute-apps.txt ]] || { printf 'FAIL: GPU0 compute apps remain\n'; exit 2; }

run_child() {
  local tag=$1 role=$2 kind=$3 mode=${4:-off} tokens=${5:-} rc=0 start end
  local -a argv flags=() envs=(CUDA_VISIBLE_DEVICES=0)
  while IFS= read -r variable; do unset "$variable"; done < <(compgen -v MESH_SPECIALIZE_ || true)
  if [[ $role == on ]]; then envs+=(MESH_SPECIALIZE_FP8_ADD_K17408_CODEGEN=loads-first); fi
  if [[ $kind == score ]]; then
    envs+=(MESH_SPECIALIZE_SCORE_LOGITS_HASH=on)
    scope=k17408-pairs-score-$role-$$
    scopes+=("$scope.scope")
    argv=(env "${envs[@]}" systemd-run --user --scope --unit="$scope" -p MemoryMax=16G timeout --kill-after=30s 7200 "$xtask" specialize qwen-model-score --artifact "$model" --streams "$streams" --context 512 --stride 256 --ptx "$ptx" --device 0 --output "$out/score-$role")
  else
    envs+=("MESH_SPECIALIZE_SPECULATION=$mode" MESH_SPECIALIZE_KV_DTYPE=bf16)
    argv=(env "${envs[@]}" timeout --foreground --kill-after=30s 1500 "$xtask" specialize qwen-model-bench --artifact "$model" --tokens "@$tokens" --output-tokens 256 --repetitions 1 --ptx "$ptx" --device 0 --output "$out/raw/$tag.json")
  fi
  group_receipt=$out/$tag.pgid
  printf 'RUN %s %s\n' "$tag" "$(date -Is)"
  start=$(date +%s.%N)
  setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$group_receipt" "${argv[@]}" > "$out/raw/$tag.log" 2>&1 &
  child_pid=$!
  wait "$child_pid" || rc=$?
  if [[ $kind == score ]]; then systemctl --user stop "$scope.scope" >> "$out/services.log" 2>&1 || true; fi
  stop_owned_group || rc=99
  child_pid=
  end=$(date +%s.%N)
  jq -n --argjson rc "$rc" --argjson start "$start" --argjson end "$end" --args '{rc:$rc,wall_seconds:($end-$start),environment:$ARGS.positional}' "${envs[@]}" > "$out/$tag.run.json"
  printf 'DONE %s rc=%s wall=%s\n' "$tag" "$rc" "$(jq -r .wall_seconds "$out/$tag.run.json")"
  if [[ $rc == 99 ]]; then exit 99; fi
  return 0
}
xtask=$R/bundle/xtask
ptx=$R/bundle/probes.ptx
model=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
streams=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json
mkdir "$out/raw"
: > "$out/samples.jsonl"
run_child score-off off score
run_child score-on on score
evidence score
run_child pilot off bench off "$out/inputs/wiki-2k.txt"
evidence design
mapfile -t cells < "$out/cells.txt"
for ((rep=1; rep<=7; rep++)); do
  if ((rep % 2)); then
    order=AB; sides=(ninfer ours); selected=("${cells[@]}")
  else
    order=BA; sides=(ours ninfer); selected=()
    for ((i=${#cells[@]}-1; i>=0; i--)); do selected+=("${cells[$i]}"); done
  fi
  for cell in "${selected[@]}"; do
    cfg=${cell%%,*}; n=${cell##*=}; mode=${cfg%%-*}
    if [[ $mode == mtp0 ]]; then mode=off; fi
    if [[ $n == 512 ]]; then tokens=$out/inputs/pg19-512.txt; else tokens=$out/inputs/wiki-2k.txt; fi
    for pos in 0 1; do
      side=${sides[$pos]}
      if [[ $side == ninfer ]]; then role=off; else role=on; fi
      tag=$cfg-in$n-rep$rep-$role
      run_child "$tag" "$role" bench "$mode" "$tokens"
      python3 "$R/k17408-tools/k17408-evidence.py" sample "$side" "$cfg" "$n" "$rep" "$order" "$pos" "$tag"
    done
  done
  printf 'REP %s/7 complete\n' "$rep"
done
report_rc=0
python3 "$R/k17408-tools/stats.py" report --jsonl "$out/samples.jsonl" --expect-cells "$out/cells.txt" --out-md "$out/report.md" --out-json "$out/report.json" > "$out/report.log" 2>&1 || report_rc=$?
jq -n --argjson rc "$report_rc" '$rc' > "$out/report-exit.json"
gate_rc=0
python3 "$R/k17408-tools/report_gate.py" --report "$out/report.json" --samples "$out/samples.jsonl" --expect-cells "$out/cells.txt" --required-pairs 7 --out "$out/gate.json" > "$out/gate.log" 2>&1 || gate_rc=$?
jq -n --argjson rc "$gate_rc" '$rc' > "$out/gate-exit.json"
printf 'REPORT_EXIT=%s GATE_EXIT=%s\n' "$report_rc" "$gate_rc"
exit "$gate_rc"
