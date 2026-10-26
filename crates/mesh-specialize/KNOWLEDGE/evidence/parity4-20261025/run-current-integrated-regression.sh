#!/usr/bin/env bash
# Serial native CPU regression; no CUDA context, model command or service change.
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC="$ROOT/down-family-integrated-20261026"
OUT="$ROOT/current-integrated-regression-20261026"
mkdir "$OUT"
export TMPDIR="$ROOT/tmp" CARGO_TARGET_DIR="$ROOT/tmp/target"
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:$PATH"
exec 8>/tmp/mesh-specialize-build.lock
flock -n 8
cd "$SRC"
find crates/mesh-specialize/src crates/mesh-specialize/reference tools/xtask/src \
    -type f -name '*.rs' -print0 | sort -z | xargs -0 sha256sum > "$OUT/source-before.sha256"
engine=0
just with-lld cargo test -p mesh-specialize --lib > "$OUT/engine.log" 2>&1 || engine=$?
printf 'CURRENT_INTEGRATED_ENGINE_EXIT=%s\n' "$engine"
runner=0
just with-lld cargo test -p xtask > "$OUT/runner.log" 2>&1 || runner=$?
printf 'CURRENT_INTEGRATED_RUNNER_EXIT=%s\n' "$runner"
binding=0
sha256sum --check "$OUT/source-before.sha256" > "$OUT/source-after-check.log" 2>&1 || binding=$?
jq -n --argjson engine "$engine" --argjson runner "$runner" --argjson binding "$binding" \
    '{engine_exit:$engine,runner_exit:$runner,source_binding_exit:$binding,
      scope:"Current retained-source loader and projection diagnostic integrated native regression; no GPU proof"}' > "$OUT/result.json"
sha256sum "$OUT"/*.log "$OUT/result.json" > "$OUT/outputs.sha256"
printf 'CURRENT_INTEGRATED_REGRESSION engine=%s runner=%s binding=%s\n' "$engine" "$runner" "$binding"
[[ $engine == 0 && $runner == 0 && $binding == 0 ]]
