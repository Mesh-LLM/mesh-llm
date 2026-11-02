#!/usr/bin/env bash
# CPU-only helper gates. This script never initializes CUDA or takes the GPU lock.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-fp8vattn
OUT=$RT/helper-fp8vattn-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-fp8vattn
cd "$SRC"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    printf 'FP8VATTN_GATE_START %s\n' "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf 'FP8VATTN_GATE_PASS %s\n' "$name"
    else
        local status=$?
        printf 'FP8VATTN_GATE_FAIL %s exit=%s\n' "$name" "$status"
        return "$status"
    fi
}
run fmt cargo fmt --all --check
run test just with-lld cargo test -p mesh-specialize --lib
run check just with-lld cargo check -p mesh-specialize -p xtask
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
# Same absolute-toolchain NVPTX build as RT/inputs/headbundle2.sh, isolated target.
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
    --target-dir "$CARGO_TARGET_DIR/nvptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes-raw.ptx"
printf 'FP8VATTN_HOST_PTX_PASS\n'
