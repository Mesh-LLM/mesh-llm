#!/usr/bin/env bash
# Slim 2026-10-25 state-byte outputs: drop only */case-NNNN-bytes/.tmp* raw state payloads.
# Per dir: removed-manifest.txt (sha256 size path of each payload), kept.sha256 (every kept file),
# cross-check payload sha256 against case-*.json "path"/"sha256" records, delete only if all match.
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
REC=$RT/tmp/cleanup-receipt-slim-20261030.txt
cd "$RT"
DIRS="head-long verify-full-state verify-fold-state head-edges head-safety head-eos default-proof smoke failure-smoke
head-divergence head-divergence-baseline-verify head-divergence-eager verify-fused-gdn-long-on verify-fused-gdn-on
verify-long-round36 verify-original256-both-margin verify-original256-margin verify-same-state"
{
  echo "# slim 10-25 state-byte payloads $(date -Iseconds)"
  echo "# method: payload = files under <dir>/**/case-NNNN-bytes/.tmp* (raw state written by qwen-prefill-boundary-check)"
  echo "# per dir: removed-manifest.txt (sha256 bytes path), kept.sha256 (sha256sum of every kept file); deletion only if every payload sha256 equals the sha256 recorded in case-*.json"
  echo "## df before"; df -h /home
} >> "$REC"
total=0
for d in $DIRS; do
  [ -d "$d" ] || { echo "SKIP $d missing" >> "$REC"; continue; }
  if [ -n "$(find "$d" -newermt 2026-10-28 -print -quit)" ]; then echo "SKIP $d has files newer than 2026-10-28" >> "$REC"; continue; fi
  before=$(du -sk "$d" | cut -f1)
  find "$d" -type f -path '*/case-[0-9][0-9][0-9][0-9]-bytes/.tmp*' -print0 > "$RT/tmp/slim-$d.list0"
  n=$(tr -cd '\0' < "$RT/tmp/slim-$d.list0" | wc -c)
  # manifest: sha256 bytes abs-path (abs path matches what case JSON recorded)
  xargs -0 -P 8 -n 64 sh -c 'for f; do s=$(stat -c %s "$f"); h=$(sha256sum "$f" | cut -d" " -f1); printf "%s %s %s\n" "$h" "$s" "'"$RT"'/$f"; done' _ \
    < "$RT/tmp/slim-$d.list0" | sort -k3 > "$d/removed-manifest.txt"
  m=$(wc -l < "$d/removed-manifest.txt")
  # cross-check against case JSON records
  python3 - "$d" > "$RT/tmp/slim-$d.check" <<'PY'
import json, sys, glob, os
d = sys.argv[1]
rec = {}
def walk(o):
    if isinstance(o, dict):
        if isinstance(o.get("path"), str) and "-bytes/.tmp" in o["path"] and "sha256" in o:
            rec.setdefault(o["path"], set()).add((o["sha256"], o.get("bytes")))
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
for j in glob.glob(os.path.join(d, "**", "case-*.json"), recursive=True):
    walk(json.load(open(j)))
man = {}
for line in open(os.path.join(d, "removed-manifest.txt")):
    h, s, p = line.rstrip("\n").split(" ", 2)
    man[p] = (h, int(s))
bad = unref = 0
for p, (h, s) in man.items():
    r = rec.get(p)
    if r is None: unref += 1; continue
    if any(rh != h or (rb is not None and rb != s) for rh, rb in r): bad += 1
missing = sum(1 for p in rec if p not in man)
print(f"payloads={len(man)} json_refs={len(rec)} matched={len(man)-bad-unref} mismatched={bad} unreferenced={unref} json_refs_missing_file={missing}")
PY
  chk=$(cat "$RT/tmp/slim-$d.check")
  # kept files: everything not a payload (manifest included)
  find "$d" -type f ! -path '*/case-[0-9][0-9][0-9][0-9]-bytes/.tmp*' ! -name kept.sha256 -print0 | sort -z | xargs -0 sha256sum > "$d/kept.sha256"
  k=$(wc -l < "$d/kept.sha256")
  if [ "$n" != "$m" ] || ! grep -q 'mismatched=0 ' <<<"$chk"; then
    echo "SKIP $d manifest/check failed: list=$n manifest=$m $chk (nothing deleted)" >> "$REC"; continue
  fi
  xargs -0 rm -f -- < "$RT/tmp/slim-$d.list0"
  left=$(find "$d" -type f -path '*/case-[0-9][0-9][0-9][0-9]-bytes/.tmp*' | wc -l)
  after=$(du -sk "$d" | cut -f1)
  total=$((total + before - after))
  echo "slim $d removed_files=$m before=${before}K after=${after}K freed=$((before-after))K kept_files=$k payload_left=$left check: $chk manifest=$RT/$d/removed-manifest.txt kept=$RT/$d/kept.sha256" >> "$REC"
  rm -f "$RT/tmp/slim-$d.list0" "$RT/tmp/slim-$d.check"
done
{
  echo "SKIP verify-fusion-quality: no case-*-bytes payload; its *.scores.bin are inputs to validation/scripts/compare_scores.py (run-verify-fusion-quality.sh), kept whole"
  echo "## total freed ${total}K ($(awk -v k=$total 'BEGIN{printf "%.1f GiB", k/1048576}'))"
  echo "## df after"; df -h /home
  echo "SLIM_DONE $(date -Iseconds)"
} >> "$REC"
