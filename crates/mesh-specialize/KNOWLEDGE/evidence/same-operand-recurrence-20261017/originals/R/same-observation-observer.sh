#!/bin/bash
set -u
root=/home/ndizazzo/dev/mesh/worktrees/same-operand-observation-20261017.2blOQe
unit=same-operand-observation-2blOQe.service
while true; do
    date --iso-8601=seconds
    state=$(systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID -p Result -p ExecMainStatus)
    printf '%s\n' "$state"
    if [[ "$state" == *"MainPID=0"* ]] && [[ "$state" == *"SubState=exited"* || "$state" == *"ActiveState=failed"* ]]; then
        break
    fi
    sleep 5
done > "$root/observer.log" 2>&1
touch "$root/observer-exited"
