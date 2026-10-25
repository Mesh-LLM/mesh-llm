#!/usr/bin/env bash
# Fast matched pass: OURS at new stage-3 defaults (KV=fp8 only) vs NInfer dev 2c94555b.
set -uo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/stage3-defaults-20261025
NI=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
X=$ROOT/bundle/xtask
P=$ROOT/bundle/probes.ptx
NBASE="--host 127.0.0.1 --port 18235 --device 0 --max-context 40960 --context-capacity auto --max-concurrency 1 --prefill-chunk 2048 --no-prefix-reuse --temperature 0 --no-thinking --max-tokens 256"
cd "$ROOT"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$ROOT/services-before.txt"
docker ps -a --format '{{.Names}} {{.Status}}' > "$ROOT/containers-before.txt"
R=$ROOT/src OURS_XTASK="$X" PTX="$P" NINFER="$NI" NINFER_XTASK="$X" \
  EXPECTED_NINFER_HEAD=$(git -C "$NI" rev-parse HEAD) \
  NINFER_BASE_ARGS="$NBASE" \
  REPS=3 FP8_KV_OURS=on CONFIGS="mtp4-fp8" INPUTS="pg19-8k:8192 wiki-32k:32767" \
  bash "$ROOT/runner/run-matched.sh" "$ROOT/matched-defaults" > "$ROOT/matched-defaults.console.log" 2>&1
rc=$?
printf 'MATCHED_EXIT=%s at %s\n' "$rc" "$(date --iso-8601=seconds)"
docker ps -a --format '{{.Names}} {{.Status}}' > "$ROOT/containers-after.txt"
for u in ninfer-qwen38.service battlecity-comfy.service; do printf '%s %s\n' "$u" "$(systemctl --user is-active $u)"; done > "$ROOT/services-after.txt"
