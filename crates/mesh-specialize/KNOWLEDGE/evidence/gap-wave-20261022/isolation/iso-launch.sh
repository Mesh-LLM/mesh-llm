#!/usr/bin/env bash
# iso-launch.sh: wait for the batch to exit, take the GPU lock, run each isolation spec line from iso-specs.txt.
set -Euo pipefail
R=/home/ndizazzo/dev/mesh/worktrees/gap-wave-20261022
exec >>"$R/iso.console.log" 2>&1
until grep -q '^BATCH_EXIT=' "$R/launch.console.log"; do sleep 30; done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { echo ISO_EXIT=98; exit 98; }
echo "ISO_START $(date --iso-8601=seconds) services: $(systemctl --user is-active ninfer-qwen38.service battlecity-comfy.service | tr '\n' ' ')"
while read -r line; do [ -z "$line" ] && continue; eval "python3 -u $R/iso.py $R $line"; done < "$R/iso-specs.txt"
echo "ISO_EXIT=0 $(date --iso-8601=seconds)"
