#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: build-native.sh ROOT}" && pwd)
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/tmp/cache" CUDA_CACHE_PATH="$ROOT/tmp/cuda"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export CARGO_TARGET_DIR="$ROOT/tmp/target"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
exec 8>/tmp/mesh-specialize-build.lock
flock -n 8 || { printf 'NATIVE_BUILD_BUSY\n'; exit 2; }
cd "$ROOT/src"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
find crates/mesh-specialize/src tools/xtask/src -type f -name '*.rs' -print0 \
    | sort -z | xargs -0 sha256sum > "$ROOT/bundle/source-before.sha256"
sha256sum Cargo.toml Cargo.lock tools/xtask/Cargo.toml crates/mesh-specialize/Cargo.toml \
    >> "$ROOT/bundle/source-before.sha256"
just with-lld cargo test -p xtask specialize::parity_contract::tests -- --nocapture
just with-lld cargo test -p mesh-specialize --lib prefill_boundary_check
just with-lld cargo test -p mesh-specialize --lib request_timing
just with-lld cargo test -p mesh-specialize --lib kernels::cuda::stream_forward::prefill_boundary_check
just with-lld cargo test -p mesh-specialize --lib report_tests::valid_verify_chain_and_cursors_cannot_mask_wrong_greedy_ids
just with-lld cargo test -p mesh-specialize --lib prefill_norm_rsqrt_reference
just with-lld cargo test -p mesh-specialize --lib prefill_residual_norm
just with-lld cargo test -p mesh-specialize --lib gdn_fusion_schedule
just with-lld cargo clippy -p mesh-specialize --all-targets -- -D warnings
just with-lld cargo clippy -p xtask --all-targets -- -D warnings
just specialize-tools-build
cp "$CARGO_TARGET_DIR/release/xtask" "$ROOT/bundle/xtask"
sha256sum --check "$ROOT/bundle/source-before.sha256" > "$ROOT/bundle/source-after-check.txt"
sha256sum "$ROOT/bundle/xtask" "$ROOT/bundle/probes.ptx" > "$ROOT/bundle/hashes.txt"
printf 'NATIVE_BUILD_COMPLETE\n'
