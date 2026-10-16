#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
temp=$(mktemp -d)
for scenario in active inactive unhealthy; do
  mkdir "$temp/$scenario"
  rc=0
  (
    out=$temp/$scenario
    systemctl() {
      if [[ $2 == is-active ]]; then
        if [[ ${3:-} == --quiet ]]; then return 0; fi
        if [[ $scenario == inactive || $3 == battlecity-comfy.service ]]; then
          printf 'inactive\n'
          return 3
        fi
        printf 'active\n'
        return 0
      fi
      printf '%s %s\n' "$2" "$3" >> "$out/service-actions.txt"
    }
    nvidia-smi() { return 0; }
    curl() { if [[ $scenario == unhealthy ]]; then printf 503; else printf 200; fi; }
    sleep() { return 0; }
    source "$here/lifecycle.sh"
    isolate_gpu
    exit 7
  ) || rc=$?
  if [[ $scenario == unhealthy ]]; then test "$rc" = 99; else test "$rc" = 7; fi
  if [[ $scenario == inactive ]]; then
    test ! -e "$temp/$scenario/service-actions.txt"
  else
    expected=$'stop ninfer-qwen38.service\nstart ninfer-qwen38.service'
    actual=$(<"$temp/$scenario/service-actions.txt")
    test "$actual" = "$expected"
  fi
  jq -e --argjson expected "$([[ $scenario == unhealthy ]] && printf false || printf true)" \
    '.restored == $expected and .run_rc == 7' "$temp/$scenario/cleanup.json" >/dev/null
  printf '%s cleanup exit=%s\n' "$scenario" "$rc"
done
