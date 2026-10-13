#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(mktemp -d)
real_python=$(command -v python3)
export REAL_PYTHON=$real_python
trap 'rm -rf -- "$root"' EXIT
mkdir "$root/bin" "$root/runner" "$root/data"
cp "$here/w77.sh" "$root/runner/w77.sh"
: > "$root/runner/w77_check.py"
export FIXTURE_ROOT=$root
export PATH="$root/bin:$PATH"

cat > "$root/bin/systemctl" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == --user ]] || exit 80
action=$2
unit=${!#}
case $unit in ninfer-qwen38.service|battlecity-comfy.service) ;; *) exit 81 ;; esac
printf '%s %s\n' "$action" "$unit" >> "$FIXTURE_ROOT/services"
state_file=$FIXTURE_ROOT/$unit
case $action in
  is-active)
    state=$(< "$state_file")
    [[ ${3:-} == --quiet ]] || printf '%s\n' "$state"
    [[ $state == active ]] || exit 3 ;;
  stop) printf 'inactive\n' > "$state_file" ;;
  start)
    [[ ${SCENARIO:-} != restore-failure ]] || exit 82
    if [[ ${SCENARIO:-} == term ]]; then
      while read -r owned_pid; do
        if kill -0 "$owned_pid" 2>/dev/null; then exit 97; fi
      done < "$FIXTURE_ROOT/owned-pids"
    fi
    printf 'active\n' > "$state_file" ;;
  *) exit 83 ;;
esac
STUB
cat > "$root/bin/flock" <<'STUB'
#!/usr/bin/env bash
[[ $* == '-x 9' ]] || exit 84
printf 'locked\n' >> "$FIXTURE_ROOT/lock"
STUB
cat > "$root/bin/timeout" <<'STUB'
#!/usr/bin/env bash
[[ $1 == --foreground ]] || exit 85
shift
[[ $1 == --kill-after=30s && $2 == 1500 ]] || exit 85
shift 2
exec "$@"
STUB
cat > "$root/bin/setsid" <<'STUB'
#!/usr/bin/env bash
exec "$REAL_PYTHON" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
STUB
cat > "$root/bin/curl" <<'STUB'
#!/usr/bin/env bash
[[ ${!#} == http://127.0.0.1:1235/health ]] || exit 86
if [[ ${SCENARIO:-} == health-failure ]]; then printf '503'; else printf '200'; fi
STUB
cat > "$root/bin/sleep" <<'STUB'
#!/usr/bin/env bash
if [[ ${SCENARIO:-} == term ]]; then exec /bin/sleep 0.05; fi
exit 0
STUB
cat > "$root/bin/python3" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
if [[ ${REAL_CHECKER:-false} == true ]]; then exec "$REAL_PYTHON" "$@"; fi
[[ $1 == "$FIXTURE_ROOT/runner/w77_check.py" ]] || exit 87
action=$2
shift 2
out= id=
while (($#)); do
  case $1 in --manifest) [[ -f $2 ]]; shift 2 ;; --out) out=$2; shift 2 ;;
    --case) id=$2; shift 2 ;; *) exit 88 ;; esac
done
printf '%s %s\n' "$action" "$id" >> "$FIXTURE_ROOT/checks"
case $action in
  pair)
    [[ -f $out/$id.baseline.run.json && -f $out/$id.candidate.run.json ]] || exit 89
    for role in baseline candidate; do
      jq -e '.identity == "matched"' "$out/$id.$role.json" >/dev/null 2>&1 || exit 23
      jq -e '.rc == 0' "$out/$id.$role.run.json" >/dev/null || exit 24
    done ;;
  final)
    [[ -f $out/cleanup.json && -f $out/runner-status.json ]] || exit 90
    jq -n --arg scenario "$SCENARIO" '{schema:"stub-verdict",scenario:$scenario}' > "$out/result.json"
    [[ ${SCENARIO:-} != final-failure ]] || exit 31
    if jq -e '.restored and .owned_processes_stopped' "$out/cleanup.json" >/dev/null &&
      jq -e '.rc == 0' "$out/runner-status.json" >/dev/null; then
      : > "$out/success"
    else
      exit 25
    fi ;;
  *) exit 91 ;;
esac
STUB
cat > "$root/data/fake-xtask" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == specialize && $2 == qwen-model-bench ]] || exit 92
shift 2
[[ ${CUDA_VISIBLE_DEVICES:-} == 0 && ${MESH_SPECIALIZE_POISON:-unset} == unset ]] || exit 93
[[ ${MESH_SPECIALIZE_SPECULATION:-} == off || ${MESH_SPECIALIZE_SPECULATION:-} == mtp1 || ${MESH_SPECIALIZE_SPECULATION:-} == mtp4 ]] || exit 94
[[ ${MESH_SPECIALIZE_KV_DTYPE:-} == bf16 || ${MESH_SPECIALIZE_KV_DTYPE:-} == fp8 ]] || exit 95
out=
while (($#)); do
  case $1 in
    --artifact|--ptx) [[ -f $2 ]]; shift 2 ;;
    --tokens) [[ $2 == @* && -f ${2#@} ]]; shift 2 ;;
    --output-tokens) [[ $2 == 4 ]]; shift 2 ;;
    --repetitions) [[ $2 == 1 ]]; shift 2 ;;
    --device) [[ $2 == 0 ]]; shift 2 ;;
    --output) out=$2; shift 2 ;;
    *) exit 96 ;;
  esac
done
printf '%s\n' "${out##*/}" >> "$FIXTURE_ROOT/invocations"
if [[ ${SCENARIO:-} == term ]]; then
  printf '%s\n' "$$" > "$FIXTURE_ROOT/owned-pids"
  bash -c '
    /bin/sleep 300 &
    nested=$!
    trap '\''wait "$nested" || true; exit 0'\'' TERM
    printf "%s\n%s\n" "$$" "$nested" >> "$FIXTURE_ROOT/owned-pids"
    printf ready > "$FIXTURE_ROOT/ready"
    wait "$nested"
  ' &
  nested=$!
  trap 'wait "$nested" || true; exit 0' TERM
  wait "$nested"
  exit 0
fi
if [[ ${REAL_CHECKER:-false} == true ]]; then
  generated='[10,20,30,40]'
  [[ ${SCENARIO:-} != real-mismatch || $out != *.candidate.json ]] || generated='[10,20,99,40]'
  jq -n --arg ptx_hash "$(sha256sum "$FIXTURE_ROOT/data/probes.ptx" | cut -d ' ' -f1)" \
    --arg model_hash "$(sha256sum "$FIXTURE_ROOT/data/model with spaces" | cut -d ' ' -f1)" \
    --arg mode "$MESH_SPECIALIZE_SPECULATION" --arg kv "$MESH_SPECIALIZE_KV_DTYPE" \
    --argjson generated "$generated" '
    {completed:true,status:"completed",ptx_sha256:$ptx_hash,model_source:{source_sha256:$model_hash},
     prompt_token_ids:[1,2],prompt_tokens:2,fixed_output_tokens:4,repetition_count:1,
     speculation_mode:$mode,execution:{stream_forward:{kv_dtype:$kv}},configured_capacity:10,
     repetitions:[{generated_token_ids:$generated,speculation:{verify_argmax_chain_equal:true}}]}' > "$out"
  exit 0
fi
case ${SCENARIO:-} in
  child-failure) printf '{"identity":"matched"}\n' > "$out"; exit 17 ;;
  malformed) printf '{broken\n' > "$out" ;;
  mismatched) printf '{"identity":"wrong"}\n' > "$out" ;;
  *) printf '{"identity":"matched"}\n' > "$out" ;;
esac
STUB
chmod +x "$root/bin/"* "$root/data/fake-xtask"
printf 'model\n' > "$root/data/model with spaces"
printf 'ptx\n' > "$root/data/probes.ptx"
printf '1,2\n' > "$root/data/tokens"
digest() { local line; line=$(sha256sum -- "$1"); printf '%s\n' "${line%% *}"; }
jq -n --arg model "$root/data/model with spaces" --arg model_hash "$(digest "$root/data/model with spaces")" \
  --arg xtask "$root/data/fake-xtask" --arg xtask_hash "$(digest "$root/data/fake-xtask")" \
  --arg ptx "$root/data/probes.ptx" --arg ptx_hash "$(digest "$root/data/probes.ptx")" \
  --arg tokens "$root/data/tokens" --arg tokens_hash "$(digest "$root/data/tokens")" '
  {schema:"w77-revision-identity-v1",model:{path:$model,sha256:$model_hash},
   roles:{baseline:{revision:"292fdcc76",xtask:$xtask,xtask_sha256:$xtask_hash,ptx:$ptx,ptx_sha256:$ptx_hash},
          candidate:{revision:"af444843b",xtask:$xtask,xtask_sha256:$xtask_hash,ptx:$ptx,ptx_sha256:$ptx_hash}},
    cases:[{id:"first",tokens:$tokens,tokens_sha256:$tokens_hash,prompt_tokens:2,kv:"bf16",mode:"off",output_tokens:4},
          {id:"second",tokens:$tokens,tokens_sha256:$tokens_hash,prompt_tokens:2,kv:"fp8",mode:"mtp4",output_tokens:4}]}
' > "$root/manifest.json"

run_case() {
  local scenario=$1 expected=$2 initial=$3 rc=0 out=$root/out-$1 lines
  export SCENARIO=$scenario MESH_SPECIALIZE_POISON=must-not-leak
  printf '%s\n' "$initial" > "$root/ninfer-qwen38.service"
  printf '%s\n' "$initial" > "$root/battlecity-comfy.service"
  : > "$root/services"
  : > "$root/invocations"
  : > "$root/checks"
  if [[ $scenario == term ]]; then
    bash "$root/runner/w77.sh" "$root/manifest.json" "$out" &
    runner_pid=$!
    for ((attempt=0; attempt<200; attempt++)); do
      [[ ! -e $root/ready ]] || break
      /bin/sleep 0.05
    done
    [[ -e $root/ready ]]
    kill -TERM "$runner_pid"
    wait "$runner_pid" || rc=$?
  else
    bash "$root/runner/w77.sh" "$root/manifest.json" "$out" || rc=$?
  fi
  [[ $rc == "$expected" ]] || { printf '%s: expected %s, got %s\n' "$scenario" "$expected" "$rc" >&2; exit 1; }
  jq -e --argjson rc "$expected" '.rc == $rc and .success == ($rc == 0)' "$out/runner-result.json" >/dev/null
  if [[ ${REAL_CHECKER:-false} == true ]]; then
    jq -e --argjson rc "$expected" '.checker_rc == $rc' "$out/runner-result.json" >/dev/null
    jq -e --argjson valid "$([[ $expected == 0 ]] && printf true || printf false)" \
      '.schema == "w77-result-v1" and .valid == $valid and has("reasons") and has("evidence")' "$out/result.json" >/dev/null
  else
    jq -e --arg scenario "$scenario" '.schema == "stub-verdict" and .scenario == $scenario' "$out/result.json" >/dev/null
    [[ $(< "$root/checks") == *final* ]]
  fi
  if [[ $expected != 0 ]]; then [[ ! -e $out/success ]]; fi
  if [[ $initial == inactive ]]; then
    [[ $(< "$root/ninfer-qwen38.service") == inactive && $(< "$root/battlecity-comfy.service") == inactive ]]
    if rg -q '^(start|stop) ' "$root/services"; then exit 1; fi
    jq -e '.restored and .health_http == 0 and .ninfer_was_active == false' "$out/cleanup.json" >/dev/null
  elif [[ $scenario != restore-failure ]]; then
    [[ $(< "$root/ninfer-qwen38.service") == active && $(< "$root/battlecity-comfy.service") == active ]]
    jq -e '.ninfer_was_active == true' "$out/cleanup.json" >/dev/null
  fi
  lines=$(wc -l < "$root/invocations")
  case $scenario in
    child-failure)
      [[ $lines == 1 ]]
      jq -e '.rc == 17' "$out/first.baseline.run.json" >/dev/null
      if rg -q '^pair ' "$root/checks"; then exit 1; fi ;;
    malformed|mismatched) [[ $lines == 2 ]]; [[ ! -e $out/second.candidate.run.json ]] ;;
    identity-failure) [[ $lines == 0 ]]; jq -e '.rc == 2' "$out/first.baseline.run.json" >/dev/null ;;
    happy|inactive|final-failure|restore-failure|health-failure|real-pass|real-inactive)
      [[ $lines == 4 ]]
      [[ $(< "$root/invocations") == $'first.baseline.json\nfirst.candidate.json\nsecond.candidate.json\nsecond.baseline.json' ]] ;;
    term)
      [[ $(wc -l < "$root/owned-pids") == 3 ]]
      while read -r owned_pid; do
        if kill -0 "$owned_pid" 2>/dev/null; then exit 1; fi
      done < "$root/owned-pids"
      jq -e '.restored and .owned_processes_stopped and .health_http == 200' "$out/cleanup.json" >/dev/null
      printf 'TERM receipt: '; jq -c . "$out/cleanup.json"
      printf 'Owned PIDs gone: '; tr '\n' ' ' < "$root/owned-pids"; printf '\n' ;;
  esac
  printf 'PASS %s\n' "$scenario"
}
run_case happy 0 active
run_case child-failure 17 active
run_case malformed 23 active
run_case mismatched 23 active
run_case inactive 0 inactive
run_case restore-failure 99 active
run_case health-failure 99 active
run_case final-failure 31 active
run_case term 143 active
cp "$here/w77_check.py" "$root/runner/w77_check.py"
export REAL_CHECKER=true
run_case real-pass 0 active
run_case real-inactive 0 inactive
run_case real-mismatch 1 active
jq -e '.first_mismatch == {index:2,baseline:30,candidate:99}' "$root/out-real-mismatch/first.pair.json" >/dev/null
export REAL_CHECKER=false
printf 'mutated\n' >> "$root/data/probes.ptx"
run_case identity-failure 2 active

rc=0
bash "$root/runner/w77.sh" "$root/manifest.json" "$root/out-happy" || rc=$?
[[ $rc == 2 ]]
rc=0
bash "$root/runner/w77.sh" "$root/manifest.json" "$root/missing/out" || rc=$?
[[ $rc == 2 && ! -e $root/missing ]]
printf 'PASS output reuse and missing parent rejected\n'

for field in model.path roles.baseline.xtask roles.candidate.xtask roles.baseline.ptx roles.candidate.ptx cases.0.tokens; do
  for value in relative '@/absolute/tokens'; do
    jq --arg field "$field" --arg value "$value" 'setpath($field | split(".") | map(tonumber? // .); $value)' \
      "$root/manifest.json" > "$root/invalid.json"
    : > "$root/services"
    rc=0
    bash "$root/runner/w77.sh" "$root/invalid.json" "$root/invalid-$field-${value%%/*}" || rc=$?
    [[ $rc != 0 && ! -s $root/services ]]
  done
done
printf 'PASS nonabsolute and @ artifact paths rejected before service access\n'
printf 'ptx\n' > "$root/data/probes.ptx"
jq '.cases[0].mode = "mtp1"' "$root/manifest.json" > "$root/mtp1.json"
mv "$root/manifest.json" "$root/original.json"
mv "$root/mtp1.json" "$root/manifest.json"
export REAL_CHECKER=true
run_case real-mtp1 0 active
jq -e '.mode == "mtp1"' "$root/out-real-mtp1/first.baseline.run.json" >/dev/null
jq '.cases[0].mode = "mtp0"' "$root/manifest.json" > "$root/invalid-mode.json"
: > "$root/services"
rc=0
bash "$root/runner/w77.sh" "$root/invalid-mode.json" "$root/invalid-mode" || rc=$?
[[ $rc != 0 && ! -s $root/services ]]
printf 'PASS legacy mtp0 rejected before service access\n'
