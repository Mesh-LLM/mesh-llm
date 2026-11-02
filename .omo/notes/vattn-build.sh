#!/usr/bin/env bash
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-vattn" TMPDIR="$RT/tmp"
cd "$RT/helper-vattn"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
OUT="$RT/helper-vattn-gates"
mkdir -p "$OUT" target/specialize
run() {
    local name=$1
    shift
    printf 'GATE_START %s\n' "$name"
    "$@" > "$OUT/$name.log" 2>&1
    printf 'GATE_PASS %s\n' "$name"
}
if [[ ${1:-all} == all ]]; then
    run fmt cargo fmt --all --check
    run test just with-lld cargo test -p mesh-specialize --lib
    run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
    run check just with-lld cargo check -p mesh-specialize
fi
if [[ ${1:-all} != resource ]]; then
    run build just with-lld cargo build --release -p xtask
fi
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
# Same generated-PTX launch caps as RT/inputs/headbundle2.sh and specialize-ptx.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
run ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/probes.ptx" -o "$OUT/probes.cubin"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
sha256sum "$OUT/xtask" "$OUT/probes.ptx"
printf 'VATTN_GATES_PASS\n'
