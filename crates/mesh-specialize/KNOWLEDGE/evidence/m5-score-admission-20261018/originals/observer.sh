#!/bin/bash
set -uo pipefail
root=$1
unit=$2
while [[ $(systemctl --user show "$unit" -p ActiveState --value) == activating || $(systemctl --user show "$unit" -p ActiveState --value) == active && $(systemctl --user show "$unit" -p SubState --value) != exited ]]; do sleep 3; done
systemctl --user show "$unit" -p ActiveState -p SubState -p ExecMainCode -p ExecMainStatus -p Result -p MemoryMax > "$root/unit.terminal.txt"
systemctl --user stop "$unit"
printf '%s\n' "$?" > "$root/unit.stop.exit"
python3 "$root/run.py" "$root" cleanup > "$root/cleanup.stdout" 2> "$root/cleanup.stderr"
cleanup_rc=$?
printf '%s\n' "$cleanup_rc" > "$root/cleanup.exit"
systemctl --user reset-failed "$unit" > "$root/unit.release.stdout" 2> "$root/unit.release.stderr"
printf '%s\n' "$?" > "$root/unit.release.exit"
printf '%s\n' "$cleanup_rc" > "$root/observer.exit"
touch "$root/observer.completed"
exit "$cleanup_rc"
