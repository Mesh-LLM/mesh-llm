#!/usr/bin/env bash
# shellcheck disable=SC2034,SC2154
# Sourced only after acquiring fd 9. No service changes when this file is executed.
units=(ninfer-qwen38.service battlecity-comfy.service)
initial=()
server_pid=''
sampler_pid=''
ours_pid=''

isolate_gpu() {
  local unit state rc
  for unit in "${units[@]}"; do
    rc=0
    state=$(systemctl --user is-active "$unit") || rc=$?
    case "$state:$rc" in
      active:0) initial+=(active) ;;
      inactive:3|failed:3) initial+=(inactive) ;;
      *) return 2 ;;
    esac
  done
  printf '%s\n' "${initial[@]}" > "$out/services-before.txt"
  for index in "${!units[@]}"; do
    if [[ ${initial[$index]} == active ]]; then
      systemctl --user stop "${units[$index]}"
    fi
  done
  # Refuse unrelated GPU0 users rather than killing them.
  local processes
  processes=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  if [[ -n $processes ]]; then
    printf 'GPU0 still occupied by: %s\n' "$processes" >&2
    return 2
  fi
  return 0
}

cleanup() {
  local result=$? restored=true health=0 index
  trap - EXIT
  set +e
  if [[ -n $ours_pid ]]; then
    kill -TERM -- "-$ours_pid" 2>/dev/null
    sleep 1
    kill -KILL -- "-$ours_pid" 2>/dev/null
    wait "$ours_pid" 2>/dev/null
  fi
  if declare -F stop_server >/dev/null; then stop_server; fi
  if declare -F stop_sampler >/dev/null; then stop_sampler; fi
  for index in "${!initial[@]}"; do
    if [[ ${initial[$index]} == active ]]; then
      systemctl --user start "${units[$index]}" || restored=false
      systemctl --user is-active --quiet "${units[$index]}" || restored=false
    fi
  done
  if [[ ${initial[0]:-} == active ]]; then
    for ((attempt=0; attempt<120; attempt++)); do
      health=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
      if [[ $health == 200 ]]; then break; fi
      sleep 1
    done
    if [[ $health != 200 ]]; then restored=false; fi
  fi
  jq -n --argjson restored "$restored" --arg health "$health" --argjson rc "$result" \
    --arg ninfer "${initial[0]:-not-observed}" --arg comfy "${initial[1]:-not-observed}" \
    '{restored:$restored,health_http:$health,run_rc:$rc,initial:{ninfer:$ninfer,comfy:$comfy}}' \
    > "$out/cleanup.json" || restored=false
  if [[ $restored != true ]]; then result=99; fi
  exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
