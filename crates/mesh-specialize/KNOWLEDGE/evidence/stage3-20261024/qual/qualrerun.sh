#!/usr/bin/env bash
set -uo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/stage3-20261024/qualF; R=$ROOT
X=$R/bundle/xtask; P=$R/bundle/probes.ptx; NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b; MR=$R/runner
NBASE="--host 127.0.0.1 --port 18235 --device 0 --max-context 40960 --context-capacity auto --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --temperature 0 --no-thinking --max-tokens 256"
FAST="$(cat "$R/fastest-final.env")"
[ -e "$ROOT/matched-qualified-attempt1" ] && rm -rf "$ROOT/matched-qualified" || mv "$ROOT/matched-qualified" "$ROOT/matched-qualified-attempt1"
[ -e "$ROOT/matched-qualified-attempt1.console.log" ] || mv "$ROOT/matched-qualified.console.log" "$ROOT/matched-qualified-attempt1.console.log"
rc=0
R="$R/src" OURS_XTASK="$X" PTX="$P" NINFER="$NI" NINFER_XTASK="$X" EXPECTED_NINFER_HEAD=$(git -C "$NI" rev-parse HEAD) \
  NINFER_BASE_ARGS="$NBASE" NINFER_FASTEST_ARGS="--kv-dtype fp8 --spec mtp --draft-tokens 4 --proposal-head optimized" \
  REPS=7 FP8_KV_OURS=on CONFIGS="mtp4-fp8" INPUTS="pg19-8k:8192 wiki-32k:32767" \
  OURS_FASTEST_ENV="$FAST" OURS_FASTEST_LONG_ENV="$FAST" OURS_FP8_EXTRA_ENV="$(cat "$ROOT/qualified-fp8-extra-final.env")" \
  bash "$MR/run-matched.sh" "$ROOT/matched-qualified" > "$ROOT/matched-qualified.console.log" 2>&1 || rc=$?
printf 'QUALRERUN matched-qualified rc=%s %s\n' "$rc" "$(date --iso-8601=seconds)" >> "$ROOT/qualrerun.console.log"
