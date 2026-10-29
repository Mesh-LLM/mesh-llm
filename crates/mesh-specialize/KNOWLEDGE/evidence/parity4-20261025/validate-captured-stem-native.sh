#!/usr/bin/env bash
set -euo pipefail
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC="$ROOT/captured-stem-integrated-20261026"
OUT="$ROOT/captured-stem-native-gates-fixed-20261026"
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
printf 'CAPTURED_STEM_NATIVE_ENGINE_EXIT=%s\n' "$engine"
runner=0
just with-lld cargo test -p xtask > "$OUT/runner.log" 2>&1 || runner=$?
check=0
just with-lld cargo check -p mesh-specialize -p xtask > "$OUT/check.log" 2>&1 || check=$?
clippy=0
just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings > "$OUT/clippy.log" 2>&1 || clippy=$?
build=0
just specialize-tools-build > "$OUT/build.log" 2>&1 || build=$?
binding=0
sha256sum --check "$OUT/source-before.sha256" > "$OUT/source-after-check.log" 2>&1 || binding=$?
jq -n --argjson engine "$engine" --argjson runner "$runner" --argjson check "$check" \
    --argjson clippy "$clippy" --argjson build "$build" --argjson binding "$binding" \
    '{engine_exit:$engine,runner_exit:$runner,check_exit:$check,clippy_exit:$clippy,
      build_exit:$build,source_binding_exit:$binding,scope:"Captured stem diagnostic; native validation, no GPU proof"}' > "$OUT/result.json"
sha256sum "$OUT"/*.log "$OUT/result.json" > "$OUT/outputs.sha256"
printf 'CAPTURED_STEM_NATIVE engine=%s runner=%s check=%s clippy=%s build=%s binding=%s\n' \
    "$engine" "$runner" "$check" "$clippy" "$build" "$binding"
[[ $engine == 0 && $runner == 0 && $check == 0 && $clippy == 0 && $build == 0 && $binding == 0 ]]
