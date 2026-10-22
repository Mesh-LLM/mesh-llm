#!/usr/bin/env bash
set -Euo pipefail
R=$(cd "$1" && pwd); B=$2; FOL=$3
exec >>"$R/iso.console.log" 2>&1
printf 'ISO_WAIT %s\n' "$(date --iso-8601=seconds)"
until grep -q '^FOLLOWUP_EXIT=' "$FOL" 2>/dev/null; do sleep 30; done
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9 || { printf 'ISO_EXIT=98\n'; exit 98; }
before=$(systemctl --user is-active ninfer-qwen38.service || true)
if [ "$before" = active ]; then systemctl --user stop ninfer-qwen38.service; fi
printf 'ISO_START %s service_before=%s\n' "$(date --iso-8601=seconds)" "$before"
python3 -u "$R/iso.py" "$R" "$B"; rc=$?
if [ "$before" = active ]; then systemctl --user start ninfer-qwen38.service; fi
printf 'ISO_SERVICE_AFTER=%s\n' "$(systemctl --user is-active ninfer-qwen38.service || true)"
printf 'ISO_EXIT=%s\n' "$rc"
