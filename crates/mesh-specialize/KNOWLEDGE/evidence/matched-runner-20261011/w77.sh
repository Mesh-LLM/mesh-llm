#!/usr/bin/env bash
set -euo pipefail
umask 077

[[ $# == 2 ]] || { printf 'usage: bash w77.sh MANIFEST OUT\n' >&2; exit 2; }
here=$(cd -- "$(dirname -- "$0")" && pwd)
source_manifest=$1
out=$2
[[ -d $(dirname -- "$out") && ! -e $out && ! -L $out ]] || exit 2
mkdir -- "$out"
out=$(cd -- "$out" && pwd)
manifest=$out/manifest.json
jq '.' "$source_manifest" > "$manifest"
chmod 400 "$manifest"
jq -e '
  def text: type == "string" and length > 0 and (contains("\u0000") | not);
  def path: text and startswith("/");
  def digest: type == "string" and test("^[0-9a-f]{64}$");
  def positive: type == "number" and . > 0 and floor == .;
  .schema == "w77-revision-identity-v1" and
  (.model.path | path) and (.model.sha256 | digest) and
  ([.roles.baseline, .roles.candidate] | all(.[];
    (.revision | text) and (.xtask | path) and (.xtask_sha256 | digest) and
    (.ptx | path) and (.ptx_sha256 | digest))) and
  (.cases | type == "array" and length > 0) and
  (.cases | all(.[]; (.id | type == "string" and test("^[A-Za-z0-9][A-Za-z0-9_-]*$")) and
    (.tokens | path) and (.tokens_sha256 | digest) and (.prompt_tokens | positive) and
    (.output_tokens | positive) and (.kv == "bf16" or .kv == "fp8") and
    (.mode == "off" or .mode == "mtp1" or .mode == "mtp4"))) and
  ([.cases[].id] | length == (unique | length))
' "$manifest" > /dev/null
[[ -f $here/w77_check.py ]] || exit 2

units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
child_pid=
group_receipt=
receipt=
lock_held=false
ninfer_was_active=false

hash_file() {
  local digest_line
  digest_line=$(sha256sum -- "$1") || return "$?"
  printf '%s\n' "${digest_line%% *}"
}

write_receipt() {
  jq -n --argjson rc "$1" --arg revision "$revision" \
    --arg xtask_sha256 "$xtask_hash" --arg ptx_sha256 "$ptx_hash" \
    --arg tokens_sha256 "$tokens_hash" --arg kv "$kv" --arg mode "$mode" \
    '{rc:$rc,revision:$revision,xtask_sha256:$xtask_sha256,ptx_sha256:$ptx_sha256,
      tokens_sha256:$tokens_sha256,kv:$kv,mode:$mode}' > "$receipt"
}

stop_owned_group() {
  local attempt group
  while [[ ! -s $group_receipt ]] && kill -0 "$child_pid" 2>/dev/null; do sleep 0.01; done
  if [[ -s $group_receipt ]]; then
    group=$(< "$group_receipt")
    kill -TERM -- "-$group" 2>/dev/null || true
    for ((attempt=0; attempt<30; attempt++)); do
      kill -0 -- "-$group" 2>/dev/null || break
      sleep 1
    done
    if kill -0 -- "-$group" 2>/dev/null; then
      kill -KILL -- "-$group" 2>/dev/null || true
    fi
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
  local result=$? restored=true stopped=true health_http=0 final_rc=0 index attempt code
  trap - EXIT
  trap '' INT TERM
  set +e
  if [[ -n $child_pid ]]; then
    stop_owned_group || stopped=false
    child_pid=
    [[ -z $receipt ]] || write_receipt "$result" || restored=false
  fi
  if [[ $lock_held == true && $stopped == true ]]; then
    for index in "${!initial[@]}"; do
      if [[ ${initial[$index]} == active ]]; then
        systemctl --user start "${units[$index]}" >> "$out/services.log" 2>&1 || restored=false
        systemctl --user is-active --quiet "${units[$index]}" || restored=false
      fi
    done
    if [[ ${initial[0]:-} == active ]]; then
      for ((attempt=0; attempt<120; attempt++)); do
        code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
        if [[ $code =~ ^[0-9]{3}$ ]]; then health_http=$((10#$code)); else health_http=0; fi
        [[ $health_http == 200 ]] && break
        sleep 1
      done
      [[ $health_http == 200 ]] || restored=false
    fi
  fi
  [[ $stopped == true ]] || restored=false
  jq -n --argjson restored "$restored" --argjson health_http "$health_http" \
    --argjson ninfer_was_active "$ninfer_was_active" \
    --argjson owned_processes_stopped "$stopped" \
    '{restored:$restored,health_http:$health_http,ninfer_was_active:$ninfer_was_active,
      owned_processes_stopped:$owned_processes_stopped}' \
    > "$out/cleanup.json" || restored=false
  [[ $restored == true ]] || result=99
  jq -n --argjson rc "$result" '{rc:$rc}' > "$out/runner-status.json" || result=99
  if [[ $lock_held == true ]]; then
    python3 "$here/w77_check.py" final --manifest "$manifest" --out "$out" \
      > "$out/final-check.log" 2>&1 || final_rc=$?
  fi
  if [[ $result == 0 ]]; then result=$final_rc; fi
  jq -n --argjson rc "$result" --argjson checker_rc "$final_rc" --argjson restored "$restored" \
    '{rc:$rc,checker_rc:$checker_rc,restored:$restored,success:($rc == 0 and $restored)}' \
    > "$out/runner-result.json" || result=99
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -x 9
lock_held=true

for unit in "${units[@]}"; do
  state_rc=0
  state=$(systemctl --user is-active "$unit") || state_rc=$?
  case "$state:$state_rc" in
    active:0) initial+=(active) ;;
    inactive:3|failed:3) initial+=(inactive) ;;
    *) exit 2 ;;
  esac
done
[[ ${initial[0]} != active ]] || ninfer_was_active=true
jq -n --arg ninfer "${initial[0]}" --arg comfy "${initial[1]}" \
  '{"ninfer-qwen38.service":$ninfer,"battlecity-comfy.service":$comfy}' > "$out/services-before.json"
for index in "${!units[@]}"; do
  if [[ ${initial[$index]} == active ]]; then
    systemctl --user stop "${units[$index]}" >> "$out/services.log" 2>&1
    state_rc=0
    state=$(systemctl --user is-active "${units[$index]}") || state_rc=$?
    [[ $state == inactive && $state_rc == 3 ]] || exit 2
  fi
done

while IFS= read -r variable; do unset "$variable"; done < <(compgen -v MESH_SPECIALIZE_ || true)
model=$(jq -r '.model.path' "$manifest")
[[ $(hash_file "$model") == "$(jq -r '.model.sha256' "$manifest")" ]] || exit 2
count=$(jq '.cases | length' "$manifest")
for ((case_index=0; case_index<count; case_index++)); do
  case_json=$(jq -c --argjson index "$case_index" '.cases[$index]' "$manifest")
  id=$(jq -r '.id' <<< "$case_json")
  tokens=$(jq -r '.tokens' <<< "$case_json")
  kv=$(jq -r '.kv' <<< "$case_json")
  mode=$(jq -r '.mode' <<< "$case_json")
  output_tokens=$(jq -r '.output_tokens' <<< "$case_json")
  roles=(baseline candidate)
  if ((case_index % 2)); then roles=(candidate baseline); fi
  for role in "${roles[@]}"; do
    role_json=$(jq -c --arg role "$role" '.roles[$role]' "$manifest")
    xtask=$(jq -r '.xtask' <<< "$role_json")
    ptx=$(jq -r '.ptx' <<< "$role_json")
    revision=$(jq -r '.revision' <<< "$role_json")
    receipt=$out/$id.$role.run.json
    xtask_hash=$(hash_file "$xtask")
    ptx_hash=$(hash_file "$ptx")
    tokens_hash=$(hash_file "$tokens")
    rc=0
    if [[ ! -x $xtask || $xtask_hash != "$(jq -r '.xtask_sha256' <<< "$role_json")" ||
      $ptx_hash != "$(jq -r '.ptx_sha256' <<< "$role_json")" ||
      $tokens_hash != "$(jq -r '.tokens_sha256' <<< "$case_json")" ]]; then
      rc=2
    else
      group_receipt=$out/$id.$role.pgid
      MESH_SPECIALIZE_SPECULATION=$mode MESH_SPECIALIZE_KV_DTYPE=$kv CUDA_VISIBLE_DEVICES=0 \
        setsid bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$group_receipt" \
        timeout --foreground --kill-after=30s 1500 "$xtask" specialize qwen-model-bench \
        --artifact "$model" --tokens "@$tokens" --output-tokens "$output_tokens" \
        --repetitions 1 --ptx "$ptx" --device 0 --output "$out/$id.$role.json" \
        > "$out/$id.$role.log" 2>&1 &
      child_pid=$!
      wait "$child_pid" || rc=$?
      stop_owned_group || rc=99
      child_pid=
    fi
    write_receipt "$rc"
    receipt=
    [[ $rc == 0 ]] || exit "$rc"
  done
  [[ -f $out/$id.baseline.run.json && -f $out/$id.candidate.run.json ]]
  python3 "$here/w77_check.py" pair --manifest "$manifest" --out "$out" --case "$id" \
    > "$out/$id.check.log" 2>&1
done
