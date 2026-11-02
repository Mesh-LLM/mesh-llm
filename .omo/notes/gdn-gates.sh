#!/usr/bin/env bash
# CPU-only helper gates. Does not create a CUDA context or acquire the GPU lock.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-gdn" TMPDIR="$RT/tmp"
export CUDA_VISIBLE_DEVICES=''
cd "$RT/helper-gdn"
OUT="$RT/helper-gdn-gates"
mkdir -p "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    local rc=0
    "$@" > "$OUT/$name.log" 2>&1 || rc=$?
    printf 'GDN_GATE %s exit=%s\n' "$name" "$rc" | tee -a "$OUT/status.log"
    return "$rc"
}
run fmt just with-lld cargo fmt -p mesh-specialize --check
run device-fmt rustfmt --edition 2024 --config skip_children=true --check \
    crates/mesh-specialize/kernels/nvptx/gdn_verify_v2.rs \
    crates/mesh-specialize/kernels/nvptx/gdn_verify_prepare.rs \
    crates/mesh-specialize/kernels/nvptx/probes.rs
run test just with-lld cargo test -p mesh-specialize --lib
run check just with-lld cargo check -p mesh-specialize -p xtask
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
# Same pinned rustc, target, core rebuild, and optimization as inputs/headbundle2.sh.
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    just with-lld cargo build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$RT/tmp/target-gdn-ptx"
cp "$RT/tmp/target-gdn-ptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes.ptx"
# Required generated-PTX launch constraints from inputs/headbundle2.sh.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
run ptxas ptxas -arch=sm_120a -v "$OUT/probes.ptx" -o "$OUT/probes.cubin"
sha256sum "$OUT/xtask" "$OUT/probes.ptx" > "$OUT/SHA256SUMS"
printf 'GDN_GATES_PASS\n'
