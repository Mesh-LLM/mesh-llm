#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
OUT=${2:?new evidence directory}
XTASK="$ROOT/tmp/gdn-oracle-widths-target/release/xtask"
PTX="$ROOT/final-bundle-61d5e2a4f1/probes.ptx"
SOURCE="$ROOT/gdn-oracle-widths-61d5e2a4f1/crates/mesh-specialize/src/kernels/cuda/verify_small_t_trial.rs"
mkdir "$OUT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 86400 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
export CUDA_VISIBLE_DEVICES=0 TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
sha256sum "$XTASK" "$PTX" "$SOURCE" "$0" > "$OUT/inputs.sha256"
printf 'GDN_FULL_WIDTH_ORACLE_START\n'
timeout --kill-after=30s 7200 "$XTASK" specialize verify-small-t-check \
    --ptx "$PTX" --device 0 --output "$OUT/check.json" > "$OUT/check.log" 2>&1
jq -e '
    .all_passed == true and
    ([.cases[] | select(.kernel == "fp8_a16_sliced_t16_w4s1" and .k == 5120 and
        (.n == 10240 or .n == 6144) and (.tokens >= 6 and .tokens <= 10))] as $cases |
        ($cases | length) == 10 and
        ([$cases[] | [.n, .tokens]] | unique | length) == 10 and
        all($cases[]; .passed == true and .guard_intact == true and
            .repeat_bit_identical == true and .bf16_matches_raw_rne == true and
            .finite == true and .within_bound == true and .unwritten_words == 0))
' "$OUT/check.json" > /dev/null
sha256sum "$OUT/check.json" "$OUT/check.log" > "$OUT/results.sha256"
printf 'GDN_FULL_WIDTH_ORACLE_PASS required_cases=10\n'
