#!/bin/bash
set -u
root=$1
unit=n5-verify-observation-${root##*.}.service
systemd-run --user --wait --unit="$unit" --property=MemoryMax=48G --property=KillMode=control-group --property=TimeoutStopSec=240 --property=WorkingDirectory="$root" --property=StandardOutput="append:$root/orchestrator.log" --property=StandardError="append:$root/orchestrator.log" /usr/bin/python3 -B "$root/n5-runner.py" > "$root/observer.log" 2>&1
rc=$?
printf '%s\n' "$rc" > "$root/observer-exit.txt"
systemctl --user show "$unit" -p ActiveState -p SubState -p MainPID -p ExecMainStatus -p Result > "$root/unit-terminal.txt"
touch "$root/observer-exited"
