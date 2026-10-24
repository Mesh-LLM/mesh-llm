#!/usr/bin/env bash
# final-attribution.sh QF PROFILE0 OUT: all-flags ours (from QF/run) vs Phase-0 NInfer dev profiles (PROFILE0), same scripts.
set -euo pipefail
QF=$1; P0=$2; OUT=$3
mkdir -p "$OUT"
for f in "$P0"/ninfer-*; do ln -sfn "$f" "$OUT/$(basename "$f")"; done
for kv in fp8 bf16; do for p in pg19-8k wiki-32k; do
  ln -sfn "$QF/run/profile-all-$kv-$p.json" "$OUT/ours-$kv-$p.json"
done; done
for p in pg19-8k wiki-32k; do
  ln -sfn "$QF/run/ours-round-$p.nsys-rep" "$OUT/ours-round-$p.nsys-rep"
  ln -sfn "$QF/run/ours-round-$p.json" "$OUT/ours-round-$p.json"
done
python3 "$QF/attribute.py" "$OUT" > "$OUT/prefill-attribution.txt"
python3 "$QF/attribute_round.py" "$OUT" > "$OUT/round-attribution.txt"
printf 'ATTRIBUTION_DONE %s\n' "$OUT"
