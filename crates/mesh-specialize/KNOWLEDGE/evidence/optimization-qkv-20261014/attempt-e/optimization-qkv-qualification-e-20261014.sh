#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/home/ndizazzo/dev/mesh/worktrees/optimization-build-20261013.gx5CMO
out=$root/qkv-qualification-e
[[ -d $root && ! -e $out ]] || exit 2
mkdir "$out" "$out/inputs"
export PYTHONDONTWRITEBYTECODE=1
cp -a "$root/qkv-qualification-d/tools" "$out/tools"
cat > "$out/tools/final-e.py" <<'FINALPY'
import json,sys
from pathlib import Path
o=Path(sys.argv[1])
def load(n):
 p=o/n
 return json.loads(p.read_text()) if p.exists() else None
def san(g):
 q=load(f'san-racecheck-{g}.qualification.json')
 return 'PASS' if q and q['pass'] else 'FAIL' if q else 'NOTRUN'
ids=[load(f'pair-{n}-{r}.identity.json') for r in range(1,8) for n in (512,8192,32767)]
identity='PASS' if all(q and q['equal'] for q in ids) else 'FAIL' if any(ids) else 'NOTRUN'
gate=load('gate.json'); cleanup=load('cleanup.json')
timing='PASS' if gate and gate.get('verdict')=='PASS' and gate.get('complete') is True and load('report-exit.json')==0 and load('gate-exit.json')==0 else 'FAIL' if gate else 'NOTRUN'
result=dict(racecheck_graph=san('auto'),racecheck_eager=san('off'),identity=identity,timing_gate=timing)
result['promotion']=all(v=='PASS' for v in result.values()) and bool(cleanup and cleanup['restored'])
result['identity_pairs']=ids
(o/'result.json').write_text(json.dumps(result,indent=2)+'\n')
FINALPY
started=$(date --iso-8601=seconds)
xtask=$root/bundle/xtask
ptx=$root/bundle/probes.ptx
model=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
source_tokens=/home/ndizazzo/dev/mesh/worktrees/w77-identity-20261013.59Ofd9/inputs/32767.txt
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
child_pid='' group_receipt=''
lock_held=false
hash_file() { sha256sum "$1" | cut -d ' ' -f 1; }
stop_owned_group() {
  local attempt group
  [[ -n $child_pid ]] || return 0
  while [[ ! -s $group_receipt ]] && kill -0 "$child_pid" 2>/dev/null; do sleep 0.01; done
  if [[ -s $group_receipt ]]; then
    group=$(< "$group_receipt")
    [[ $group =~ ^[1-9][0-9]*$ ]] || return 1
    kill -TERM -- "-$group" 2>/dev/null || true
    for ((attempt=0;attempt<30;attempt++)); do
      kill -0 -- "-$group" 2>/dev/null || break
      sleep 1
    done
    if kill -0 -- "-$group" 2>/dev/null; then kill -KILL -- "-$group" 2>/dev/null || true; fi
    wait "$child_pid" 2>/dev/null || true
    for ((attempt=0;attempt<30;attempt++)); do
      kill -0 -- "-$group" 2>/dev/null || return 0
      sleep 1
    done
    return 1
  fi
  wait "$child_pid" 2>/dev/null || true
}
# shellcheck disable=SC2329
cleanup() {
  local result=$? stopped=true restored=true health_http=0 attempt index code
  trap - EXIT
  trap '' INT TERM HUP
  set +e
  stop_owned_group || stopped=false
  child_pid=''
  if [[ $lock_held == true && $stopped == true ]]; then
    for index in "${!initial[@]}"; do
      if [[ ${initial[$index]} == active ]]; then
        systemctl --user start "${units[$index]}" >> "$out/services.log" 2>&1 || restored=false
        systemctl --user is-active --quiet "${units[$index]}" || restored=false
      fi
    done
    if [[ ${initial[0]:-} == active ]]; then
      for ((attempt=0;attempt<120;attempt++)); do
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
        if [[ $code =~ ^[0-9]{3}$ ]]; then health_http=$((10#$code)); else health_http=0; fi
        [[ $health_http == 200 ]] && break
        sleep 1
      done
      [[ $health_http == 200 ]] || restored=false
    fi
  fi
  [[ $stopped == true ]] || restored=false
  jq -n --argjson restored "$restored" --argjson stopped "$stopped" --argjson health "$health_http" \
    '{restored:$restored,owned_processes_stopped:$stopped,health_http:$health}' > "$out/cleanup.json" || restored=false
  for unit in "${units[@]}"; do
    state=$(systemctl --user is-active "$unit")
    printf '%s %s\n' "$unit" "$state" >> "$out/services-after.txt"
  done
  python3 - "$out" <<'PY'
import json,sys
from pathlib import Path
o=Path(sys.argv[1]); before=json.loads((o/'services-before.json').read_text()) if (o/'services-before.json').exists() else {}
after=dict(line.split() for line in (o/'services-after.txt').read_text().splitlines())
(o/'services-after.json').write_text(json.dumps(after,indent=2)+'\n')
p=o/'cleanup.json'; q=json.loads(p.read_text()); q.update(services_before=before,services_after=after)
if before and before != after: q['restored']=False
p.write_text(json.dumps(q,indent=2)+'\n')
PY
  restored=$(jq -r .restored "$out/cleanup.json")
  [[ $restored == true ]] || result=99
  python3 "$out/tools/final-e.py" "$out" || result=99
  if [[ $(jq -r .promotion "$out/result.json") != true && $result == 0 ]]; then result=1; fi
  nvidia-smi -i 0 --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv,noheader > "$out/processes-after.csv"
  jq -n --arg started "$started" --arg finished "$(date --iso-8601=seconds)" --argjson rc "$result" \
    --argjson restored "$restored" \
    '{kind:"qkv-qualification-e",started:$started,finished:$finished,exit_code:$rc,restored:$restored}' > "$out/task-exit.json"
  printf 'TASK_EXIT=%s restored=%s health=%s\n' "$result" "$restored" "$health_http"
  printf "EXIT=%s\n" "$result"
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
[[ $(hash_file "$xtask") == 93e49c1e1ca2ed14efad016f30688edbbdf0667d6f9977ae0c9d16fee01eac05 && ! -L $xtask ]] || exit 2
[[ $(hash_file "$ptx") == 3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd && ! -L $ptx ]] || exit 2
[[ $(hash_file "$model") == 74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82 ]] || exit 2
sha256sum -c "$root/qkv-qualification-d/input-hashes.txt" > "$out/input-preflight.log"
for length in 128 512 8192 32767; do
  cp "$root/qkv-qualification-d/inputs/$length.txt" "$out/inputs/$length.txt"
done
sha256sum "$out"/inputs/*.txt > "$out/input-hashes.txt"
sha256sum "$xtask" "$ptx" "$model" "$root/optimization-qkv-parent-20261013.tar.gz" > "$out/artifact-hashes.txt"
jq -n --arg revision 20315d79ba8bc74f1f7d35049638247335ff9e03 \
  --arg overlay 6b6b6fe7389faa13a96c587e1626e75a9eda7c174050e9f138e1f660df259ce4 \
  '{source_revision:$revision,overlay_sha256:$overlay,capacity:40960,output_tokens:256,
    change:"MESH_SPECIALIZE_FP8_PREFILL_TRIPLE off/on",teacher_overlay:false,private_kernels:false,
    prior_attempt:"C/D preserved failed receipts; attempt D oom at 40960",
    racecheck_capacity:1024,racecheck_fallback_capacity:256,racecheck_capacity_reason:"attempt D oom at 40960",
    scope_properties:{MemoryMax:"40G",MemorySwapMax:"8G",ManagedOOMSwap:"auto",ManagedOOMMemoryPressure:"auto",ManagedOOMPreference:"omit"},
    scope_property_deviation:"ManagedOOMSwap=omit and ManagedOOMMemoryPressure=omit rejected Invalid argument; use ManagedOOMPreference=omit",
    ptx_sha256:"3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd",
    side_mapping:{ninfer:{role:"OFF baseline",MESH_SPECIALIZE_FP8_PREFILL_TRIPLE:"off"},ours:{role:"ON candidate",MESH_SPECIALIZE_FP8_PREFILL_TRIPLE:"on"}},
    hash_reference:"D input-hashes.txt and verified A bundle/model SHA256",
    order:"odd reps AB off/on; even reps BA on/off with reversed cell order",
    planned_racechecks:2,planned_timing_pairs:21,
    timing_scope:"session-allocation-excluded sequence wall; not complete request latency",
    inputs:"three prefixes of one pinned stream; not the full five-input NInfer matrix",
    transient_peak_measured:false,quality:"NOTRUN",independent_operator_gpu_checks:"NOTRUN"}' > "$out/manifest.json"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || exit 2
lock_held=true
date --iso-8601=seconds > "$out/gpu-lock-acquired.txt"
for unit in "${units[@]}"; do
  state_rc=0
  state=$(systemctl --user is-active "$unit") || state_rc=$?
  case "$state:$state_rc" in active:0) initial+=(active);; inactive:3|failed:3) initial+=("$state");; *) exit 2;; esac
done
jq -n --arg ninfer "${initial[0]}" --arg comfy "${initial[1]}" \
  '{"ninfer-qwen38.service":$ninfer,"battlecity-comfy.service":$comfy}' > "$out/services-before.json"
for index in "${!units[@]}"; do
  if [[ ${initial[$index]} == active ]]; then systemctl --user stop "${units[$index]}" >> "$out/services.log" 2>&1; fi
done
python3 - "$out" <<'MEMPY'
import json,sys
from pathlib import Path
m={k:int(v.split()[0])*1024 for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
used=m['SwapTotal']-m['SwapFree']
q=dict(mem_available_bytes=m['MemAvailable'],swap_total_bytes=m['SwapTotal'],swap_used_bytes=used,swap_used_fraction=used/m['SwapTotal'],minimum_mem_available_bytes=45*1024**3,maximum_swap_used_fraction=0.5)
q['pass']=m['MemAvailable']>=45*1024**3 and used<=m['SwapTotal']/2
(Path(sys.argv[1])/'memory-preflight.json').write_text(json.dumps(q,indent=2)+'\n')
print(json.dumps(q),flush=True)
if not q['pass']: raise SystemExit(2)
MEMPY
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader > "$out/gpu0-processes-exclusive.csv"
[[ ! -s $out/gpu0-processes-exclusive.csv ]] || exit 2
nvidia-smi -i 0 --query-gpu=index,name,uuid,driver_version,pstate,clocks.sm,clocks.mem,memory.used --format=csv > "$out/device.csv"
compute-sanitizer --version > "$out/sanitizer-version.txt" 2>&1
while IFS= read -r variable; do unset "$variable"; done < <(compgen -v MESH_SPECIALIZE_ || true)
run_role() {
  local stem=$1 length=$2 arm=$3 graph=$4 outputs=$5 tool=${6:-none} capacity=${7:-40960}
  while IFS= read -r variable; do unset "$variable"; done < <(compgen -v MESH_SPECIALIZE_ || true)
  printf "RUN %s %s\n" "$stem" "$(date -Is)"
  local rc=0 timeout_seconds=1800 tokens=$out/inputs/$length.txt environment argv
  local command=("$xtask" specialize qwen-model-bench --artifact "$model" --tokens "@$tokens" \
    --output-tokens "$outputs" --repetitions 1 --ptx "$ptx" --device 0 --output "$out/$stem.json" --capacity "$capacity")
  if [[ $tool != none ]]; then
    command=(compute-sanitizer --tool "$tool" --error-exitcode 97 "${command[@]}")
    timeout_seconds=5400
  fi
  local scope_unit="qkv-e-${stem}-$(date +%s).scope"
  if [[ $tool != none ]]; then
    command=(systemd-run --user --scope --unit="$scope_unit" -p MemoryMax=40G -p MemorySwapMax=8G -p ManagedOOMSwap=auto -p ManagedOOMMemoryPressure=auto -p ManagedOOMPreference=omit timeout --kill-after=30s 5400 "${command[@]}")
  fi
  local env_args=(CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_KV_DTYPE=bf16 \
    MESH_SPECIALIZE_EXECUTION=stream "MESH_SPECIALIZE_FP8_PREFILL_TRIPLE=$arm" \
    "MESH_SPECIALIZE_DECODE_GRAPH=$graph" "MESH_SPECIALIZE_VERIFY_GRAPH=$graph" MESH_SPECIALIZE_STREAM_PROFILE=off)
  environment=$(jq -cn --args '$ARGS.positional' -- "${env_args[@]}")
  argv=$(jq -cn --args '$ARGS.positional' -- timeout --foreground --kill-after=30s "$timeout_seconds" "${command[@]}")
  group_receipt=$out/$stem.pgid
  # shellcheck disable=SC2016
  env "${env_args[@]}" setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$group_receipt" \
    timeout --foreground --kill-after=30s "$timeout_seconds" "${command[@]}" > "$out/$stem.log" 2>&1 &
  child_pid=$!
  local watcher=''
  if [[ $tool != none ]]; then
    (
      while kill -0 "$child_pid" 2>/dev/null; do
        cg=$(systemctl --user show "$scope_unit" -p ControlGroup --value 2>/dev/null)
        if [[ -n $cg && -d /sys/fs/cgroup$cg ]]; then
          python3 - "$out/$stem.memory.json" "/sys/fs/cgroup$cg" <<'PEAKPY'
import json,sys
from pathlib import Path
p,c=map(Path,sys.argv[1:]); q={}
for n in ('memory.peak','memory.swap.peak','memory.events'):
 try: q[n]= (c/n).read_text().strip()
 except OSError: pass
p.write_text(json.dumps(q,indent=2)+'\n')
PEAKPY
        fi
        sleep 2
      done
    ) &
    watcher=$!
  fi
  wait "$child_pid" || rc=$?
  if [[ -n $watcher ]]; then kill "$watcher" 2>/dev/null || true; wait "$watcher" 2>/dev/null || true; fi
  if [[ $tool != none ]]; then
    systemctl --user show "$scope_unit" -p Result -p MemoryPeak -p MemorySwapPeak -p OOMPolicy > "$out/$stem.scope.txt" 2>&1 || true
    journalctl --user -u "$scope_unit" --since "$started" --no-pager > "$out/$stem.scope-journal.log" 2>&1 || true
  fi
  stop_owned_group || rc=99
  child_pid=''
  jq -n --argjson rc "$rc" --argjson env "$environment" --argjson argv "$argv" --arg tool "$tool" \
    --arg input_sha256 "$(hash_file "$tokens")" '{rc:$rc,environment:$env,env:$env,argv:$argv,tool:$tool,input_sha256:$input_sha256}' > "$out/$stem.run.json"
  printf 'DONE %s rc=%s\n' "$stem" "$rc"
  jq -n --argjson rc "$rc" '{valid:false,rc:$rc}' > "$out/$stem.check.json"
  if [[ $rc == 99 ]]; then exit 99; fi
  if [[ $rc != 0 ]]; then return "$rc"; fi
  jq -e --rawfile tokens "$tokens" --argjson count "$length" --argjson outputs "$outputs" --arg graph "$graph" --argjson capacity "$capacity" '
    def ids: split(",") | map(gsub("[[:space:]]"; "") | tonumber);
    .completed == true and (.error // null) == null and .configured_capacity == $capacity and
    .prompt_tokens == $count and .prompt_token_ids == ($tokens|ids) and .fixed_output_tokens == $outputs and
    .repetition_count == 1 and .speculation_mode == "off" and .execution.stream_forward.kv_dtype == "bf16" and
    .ptx_sha256 == "3417115d569ca6d2636e1061a95689d14b85c28de52fb6b22291920ab4c6fbfd" and
    .model_source.source_sha256 == "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82" and
    (.repetitions|length) == 1 and (.repetitions[0] | .cursor_poisoned == false and
      .prefill_cursor_past == $count and .final_cursor_past == ($count+$outputs-1) and
      (.generated_token_ids|length) == $outputs) and
    (if $graph == "off" then .execution.stream_forward.decode_graph.mode == "off"
      else .execution.stream_forward.decode_graph.mode == "on" and .execution.stream_forward.decode_graph.replays > 0 end)
  ' "$out/$stem.json" > "$out/$stem.report-check.log" || return 3
  if [[ $tool == racecheck ]]; then
    rg -Fq 'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)' "$out/$stem.log" || return 4
    if rg -q '^========= (RACECHECK|ERROR) SUMMARY: [1-9]' "$out/$stem.log"; then return 4; fi
  fi
  jq -n --arg tool "$tool" '{valid:true,tool:$tool}' > "$out/$stem.check.json"
}
for graph in auto off; do
  check_rc=0; cap=1024; stem="san-racecheck-$graph-cap$cap"
  run_role "$stem" 128 on "$graph" 6 racecheck "$cap" || check_rc=$?
  memory_died=false
  if [[ $check_rc != 0 ]]; then
    if [[ $(jq -r .rc "$out/$stem.run.json") == 137 ]] || rg -qi 'out of memory|oom.kill|oom killer|killed.*memory' "$out/$stem.log" "$out/$stem.scope-journal.log"; then memory_died=true; fi
    if [[ -f $out/$stem.memory.json ]] && python3 - "$out/$stem.memory.json" <<'OOMPY'
import json,sys
q=json.load(open(sys.argv[1])); e=dict(x.split() for x in q.get('memory.events','').splitlines())
raise SystemExit(0 if int(e.get('oom_kill',0))>0 else 1)
OOMPY
    then memory_died=true; fi
  fi
  if [[ $memory_died == true ]]; then
    cap=256; stem="san-racecheck-$graph-cap$cap"; check_rc=0
    run_role "$stem" 128 on "$graph" 6 racecheck "$cap" || check_rc=$?
  fi
  jq -n --argjson rc "$check_rc" --argjson capacity "$cap" --argjson fallback "$memory_died" --arg stem "$stem" '{check_rc:$rc,pass:($rc==0),capacity:$capacity,fallback_used:$fallback,receipt_stem:$stem}' > "$out/san-racecheck-$graph.qualification.json"
  jq --arg graph "$graph" --argjson capacity "$cap" --argjson fallback "$memory_died" '.racecheck_actual_capacities[$graph]=$capacity | .racecheck_fallback_used[$graph]=$fallback' "$out/manifest.json" > "$out/manifest.tmp"
  mv "$out/manifest.tmp" "$out/manifest.json"
done
printf '%s\n' 'mtp0-bf16,in=512' 'mtp0-bf16,in=8192' 'mtp0-bf16,in=32767' > "$out/cells.txt"
: > "$out/samples.jsonl"
for ((rep=1;rep<=7;rep++)); do
  order=AB; arms=(off on); lengths=(512 8192 32767)
  if ((rep%2==0)); then order=BA; arms=(on off); lengths=(32767 8192 512); fi
  for length in "${lengths[@]}"; do
    for pos in 0 1; do
      arm=${arms[$pos]}; side=ninfer
      if [[ $arm == on ]]; then side=ours; fi
      tag=pair-$length-$rep.$arm
      sample_rc=0
      run_role "$tag" "$length" "$arm" auto 256 || sample_rc=$?
      python3 "$out/tools/k17408-evidence.py" sample "$side" mtp0-bf16 "$length" "$rep" "$order" "$pos" "$tag"
    done
    identity_rc=0
    jq -ne --slurpfile a "$out/pair-$length-$rep.off.json" --slurpfile b "$out/pair-$length-$rep.on.json" \
      '($a[0].repetitions[0].generated_token_ids|length)==256 and ($b[0].repetitions[0].generated_token_ids|length)==256 and $a[0].repetitions[0].generated_token_ids == $b[0].repetitions[0].generated_token_ids' > "$out/pair-$length-$rep.identity-check.log" || identity_rc=$?
    jq -n --argjson rc "$identity_rc" --argjson rep "$rep" --argjson length "$length" '{rep:$rep,input_tokens:$length,equal:($rc==0),rc:$rc}' > "$out/pair-$length-$rep.identity.json"
  done
  printf 'REP %s/7 complete\n' "$rep"
done
report_rc=0
python3 "$out/tools/stats.py" report --jsonl "$out/samples.jsonl" --expect-cells "$out/cells.txt" --out-md "$out/report.md" --out-json "$out/report.json" > "$out/report.log" 2>&1 || report_rc=$?
jq -n --argjson rc "$report_rc" '$rc' > "$out/report-exit.json"
gate_rc=0
python3 "$out/tools/report_gate.py" --report "$out/report.json" --samples "$out/samples.jsonl" --expect-cells "$out/cells.txt" --required-pairs 7 --out "$out/gate.json" > "$out/gate.log" 2>&1 || gate_rc=$?
jq -n --argjson rc "$gate_rc" '$rc' > "$out/gate-exit.json"
printf 'REPORT_EXIT=%s GATE_EXIT=%s\n' "$report_rc" "$gate_rc"
exit "$gate_rc"
