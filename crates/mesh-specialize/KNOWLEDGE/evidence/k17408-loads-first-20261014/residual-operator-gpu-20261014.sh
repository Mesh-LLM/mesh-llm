#!/usr/bin/env bash
set -euo pipefail
umask 077

root=/home/ndizazzo/dev/mesh/worktrees/residual-operator-build-20261014.okOkiL
out=$root/operator-a
xtask=$root/bundle/xtask
ptx=$root/bundle/probes.ptx
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
child_pid=''
group_receipt=''
lock_held=false
stopped=true
restored=true
health_http=0
started=$(date --iso-8601=seconds)

if (( $# != 2 )) || [[ ! $1 =~ ^[0-9a-f]{64}$ || ! $2 =~ ^[0-9a-f]{64}$ ]]; then exit 2; fi
expected_xtask=$1
expected_ptx=$2
[[ -d $root && ! -L $root && ! -e $out ]] || exit 2
for artifact in "$root/bundle" "$xtask" "$ptx"; do
  [[ ! -L $artifact ]] || exit 2
done
[[ -d $root/bundle && -f $xtask && -f $ptx ]] || exit 2
[[ $(sha256sum "$xtask" | cut -d ' ' -f 1) == "$expected_xtask" ]] || exit 2
[[ $(sha256sum "$ptx" | cut -d ' ' -f 1) == "$expected_ptx" ]] || exit 2

mkdir "$out"
jq -n --arg started "$started" --argjson code 0 '{started:$started,finished:null,exit_code:$code,owned_processes_stopped:null,restored:null,health_http:null}' > "$out/task-exit.json"
jq -n '{owned_processes_stopped:null,restored:null,health_http:null,started:null,finished:null}' > "$out/cleanup.json"
trap 'cleanup $?' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

stop_owned_group() {
  local attempt group
  [[ -n $child_pid ]] || return 0
  while [[ ! -s $group_receipt ]] && kill -0 "$child_pid" 2>/dev/null; do sleep 0.05; done
  if [[ -s $group_receipt ]]; then
    group=$(< "$group_receipt")
    [[ $group =~ ^[1-9][0-9]*$ ]] || return 1
    kill -TERM -- "-$group" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      kill -0 -- "-$group" 2>/dev/null || break
      sleep 1
    done
    if kill -0 -- "-$group" 2>/dev/null; then kill -KILL -- "-$group" 2>/dev/null || true; fi
    wait "$child_pid" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      kill -0 -- "-$group" 2>/dev/null || return 0
      sleep 1
    done
    return 1
  fi
  wait "$child_pid" 2>/dev/null || true
}

cleanup() {
  local result=$1 cleanup_started finished index code
  trap - EXIT
  trap '' HUP INT TERM
  set +e
  cleanup_started=$(date --iso-8601=seconds)
  stop_owned_group || stopped=false
  child_pid=''
  if [[ $stopped == true && $lock_held == true ]]; then
    for index in "${!initial[@]}"; do
      if [[ ${initial[$index]} == active ]]; then
        systemctl --user start "${units[$index]}" >> "$out/services.log" 2>&1 || restored=false
        systemctl --user is-active --quiet "${units[$index]}" || restored=false
      fi
    done
    if [[ ${initial[0]:-} == active ]]; then
      for ((index=0; index<120; index++)); do
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
        if [[ $code =~ ^[0-9]{3}$ ]]; then health_http=$((10#$code)); else health_http=0; fi
        [[ $health_http == 200 ]] && break
        sleep 1
      done
      [[ $health_http == 200 ]] || restored=false
    fi
  fi
  [[ $stopped == true ]] || restored=false
  [[ $restored == true ]] || result=99
  finished=$(date --iso-8601=seconds)
  jq -n --arg started "$cleanup_started" --arg finished "$finished" --argjson health "$health_http" \
    --argjson stopped "$stopped" --argjson restored "$restored" \
    '{started:$started,finished:$finished,owned_processes_stopped:$stopped,restored:$restored,health_http:$health}' > "$out/cleanup.json"
  jq -n --arg started "$started" --arg finished "$finished" --argjson code "$result" \
    --argjson stopped "$stopped" --argjson restored "$restored" --argjson health "$health_http" \
    '{started:$started,finished:$finished,exit_code:$code,owned_processes_stopped:$stopped,restored:$restored,health_http:$health}' > "$out/task-exit.json"
  exit "$result"
}

exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || exit 2
lock_held=true
for unit in "${units[@]}"; do
  state_rc=0
  state=$(systemctl --user is-active "$unit") || state_rc=$?
  case "$state:$state_rc" in active:0) initial+=(active);; inactive:3|failed:3) initial+=(inactive);; *) exit 2;; esac
done
jq -n --arg ninfer "${initial[0]}" --arg comfy "${initial[1]}" \
  '{"ninfer-qwen38.service":$ninfer,"battlecity-comfy.service":$comfy}' > "$out/services-before.json"
for index in "${!units[@]}"; do
  if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}" >> "$out/services.log" 2>&1; fi
done
nvidia-smi --query-gpu=index,name,uuid,driver_version,clocks.sm,clocks.mem --format=csv > "$out/gpus.csv"
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$out/gpu0-processes-exclusive.csv"
[[ ! -s $out/gpu0-processes-exclusive.csv ]] || exit 2
compute-sanitizer --version > "$out/sanitizer-version.txt" 2>&1

run_operator() {
  local stem=$1 tool=$2 timeout_seconds=900 rc=0 argv env_json child_started variable
  local command=("$xtask" specialize candidate-fp8-add-check --ptx "$ptx" --device 0 --output "$out/$stem.json")
  local clean_env=(env)
  if [[ $tool != none ]]; then
    command=(compute-sanitizer --tool "$tool" --error-exitcode 97 "${command[@]}")
    timeout_seconds=1800
  fi
  argv=$(jq -cn --args '$ARGS.positional' -- timeout --foreground --kill-after=30s "$timeout_seconds" "${command[@]}")
  env_json=$(jq -cn '{CUDA_VISIBLE_DEVICES:"0",inherited_MESH_SPECIALIZE_variables:"removed"}')
  child_started=$(date --iso-8601=seconds)
  group_receipt=$out/$stem.pgid
  while IFS= read -r variable; do clean_env+=(-u "$variable"); done < <(compgen -v MESH_SPECIALIZE_ || true)
  "${clean_env[@]}" CUDA_VISIBLE_DEVICES=0 setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' \
    bash "$group_receipt" timeout --foreground --kill-after=30s "$timeout_seconds" "${command[@]}" > "$out/$stem.log" 2>&1 &
  child_pid=$!
  wait "$child_pid" || rc=$?
  stop_owned_group || rc=99
  child_pid=''
  jq -n --argjson rc "$rc" --argjson argv "$argv" --argjson env "$env_json" --arg tool "$tool" \
    --arg started "$child_started" --arg finished "$(date --iso-8601=seconds)" --arg pgid_file "$group_receipt" --arg log "$stem.log" \
    '{argv:$argv,rc:$rc,env:$env,tool:$tool,started:$started,finished:$finished,pgid_file:$pgid_file,log:$log}' > "$out/$stem.run.json"
  [[ $rc == 0 ]] || return "$rc"
  jq -e --arg hash "$expected_ptx" '
    .all_passed == true and .ptx_sha256 == $hash and
    .kind == "candidate-fp8-add-k17408-operator-trial" and
    .candidate == "fp8_a16_linear_add_decode_k17408_loads_first" and
    (.cases|length) == 128 and all(.cases[]; .all_passed == true and
      .report.all_passed == true and .report.guards_intact == true and
      .report.inputs_unchanged == true and .report.first_mismatch == null)
  ' "$out/$stem.json" > "$out/$stem.report-check.json" || return 3
  if [[ $tool != none ]]; then
    local summary
    if [[ $tool == racecheck ]]; then
      summary='^========= RACECHECK SUMMARY: 0 hazards displayed \(0 errors, 0 warnings\)$'
      rg -q "$summary" "$out/$stem.log" || return 4
      rg -q '^========= RACECHECK SUMMARY: [1-9][0-9]* hazards displayed' "$out/$stem.log" && return 4
    else
      rg -q '^========= ERROR SUMMARY: 0 errors$' "$out/$stem.log" || return 4
      rg -q '^========= ERROR SUMMARY: [1-9][0-9]* errors$' "$out/$stem.log" && return 4
    fi
  fi
}

run_operator normal none
run_operator memcheck memcheck
run_operator synccheck synccheck
run_operator racecheck racecheck
jq -n --arg hash "$expected_ptx" '{kind:"residual-operator-gpu-milestone",ptx_sha256:$hash,arithmetic_safety:"PASS",synthetic_safety:"PASS",model_quality:"NOTRUN",state_replay:"NOTRUN",graph_replay:"NOTRUN",model_speed:"NOTRUN",full_request_latency:"NOTRUN",transient_peak_measured:false,promotion:false}' > "$out/result.json"
