#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: build-gdn-window.sh ROOT}" && pwd)
OUT="$ROOT/gdn-window-bundle"
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/tmp/cache" CUDA_CACHE_PATH="$ROOT/tmp/cuda"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
export CARGO_TARGET_DIR="$ROOT/tmp/target"
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
exec 8>/tmp/mesh-specialize-build.lock
flock -n 8 || { printf 'GDN_WINDOW_BUILD_BUSY\n'; exit 2; }
test -d "$OUT"
test ! -e "$OUT/xtask"
cd "$ROOT/src"
find crates/mesh-specialize/src tools/xtask/src -type f -name '*.rs' -print0 \
    | sort -z | xargs -0 sha256sum > "$OUT/source-before.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
just with-lld cargo test -p mesh-specialize --lib verify_gdn_conv_arithmetic
just with-lld cargo test -p mesh-specialize --lib raw_qkv_remains_live_through_convolution
just with-lld cargo test -p mesh-specialize --lib gdn_fusion_schedule
just with-lld cargo test -p mesh-specialize --lib report_tests::valid_verify_chain_and_cursors_cannot_mask_wrong_greedy_ids
just with-lld cargo clippy -p mesh-specialize --all-targets -- -D warnings
just with-lld cargo clippy -p xtask --all-targets -- -D warnings
just specialize-tools-build
sha256sum --check "$OUT/source-before.sha256" > "$OUT/source-after-check.txt"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
sha256sum "$OUT/xtask" "$OUT/probes.ptx" > "$OUT/hashes.txt"
printf 'GDN_WINDOW_BUILD_COMPLETE\n'
