#!/bin/bash
set -eu
root=/home/ndizazzo/dev/mesh/worktrees/normalization-observation-20261017.5rdDoQ
unit=normalization-observation-5rdDoQ.service
while true; do
    state=$(systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID -p Result -p ExecMainStatus)
    printf '%s\n%s\n' "$(date --iso-8601=seconds)" "$state"
    if [[ -f "$root/orchestration-exit.json" && "$state" == *"MainPID=0"* ]]; then
        break
    fi
    sleep 5
done > "$root/observer.log" 2>&1
touch "$root/observer-exited"
