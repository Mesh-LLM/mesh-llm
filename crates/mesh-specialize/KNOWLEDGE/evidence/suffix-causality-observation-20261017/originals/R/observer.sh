#!/bin/bash
set -u
root=/home/ndizazzo/dev/mesh/worktrees/suffix-causality-observation-20261017.MwlMc8
unit=suffix-observation-MwlMc8.service
systemd-run --user --wait --unit="$unit" --property=MemoryMax=48G --property=KillMode=control-group --property=TimeoutStopSec=240 --property=WorkingDirectory="$root" --property=StandardOutput="append:$root/orchestrator.log" --property=StandardError="append:$root/orchestrator.log" /usr/bin/python3 -B "$root/runner.py" > "$root/observer.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$root/observer-exit.txt"
systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID -p ExecMainStatus -p Result > "$root/unit-terminal.txt"
touch "$root/observer-exited"
