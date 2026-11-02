#!/usr/bin/env bash
# CPU-only gates; no CUDA context or GPU lock.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
cd "$RT/helper-w4attn"
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-w4attn" TMPDIR="$RT/tmp"
O="$PWD/.omo/w4attn-build"
mkdir -p "$O"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
  local label=$1
  shift
  "$@" > "$O/$label.log" 2>&1
  printf 'W4ATTN_GATE %s PASS\n' "$label"
}
run format just with-lld cargo fmt --all
run fmt just with-lld cargo fmt --all --check
run test just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
  just with-lld cargo build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
  --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$RT/tmp/target-w4attn-ptx"
cp "$RT/tmp/target-w4attn-ptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$O/probes.ptx"
# Match headbundle2.sh's generated PTX launch-bound preparation.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$O/probes.ptx"
run ptxas ptxas -arch=sm_120a -v --entry fp8_gap_attn_t5_w4s1 "$O/probes.ptx" -o "$O/w4attn.cubin"
cp "$CARGO_TARGET_DIR/release/xtask" "$O/xtask"
sha256sum "$O/xtask" "$O/probes.ptx" > "$O/SHA256SUMS"
printf 'W4ATTN_GATES_DONE\n'
