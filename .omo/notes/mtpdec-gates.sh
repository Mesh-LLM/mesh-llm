#!/usr/bin/env bash
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-mtpdec" TMPDIR="$RT/tmp"
export CUDA_VISIBLE_DEVICES=''
cd "$RT/helper-mtpdec"
mkdir -p "$RT/helper-mtpdec-gates"
G="$RT/helper-mtpdec-gates"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    if "$@" >"$G/$name.log" 2>&1; then
        printf 'PASS %s\n' "$name"
    else
        local rc=$?
        printf 'FAIL %s rc=%s\n' "$name" "$rc"
        return "$rc"
    fi
}
# Format only this helper's host changes; preserve unrelated HEAD formatting.
run format rustfmt --edition 2024 \
    crates/mesh-specialize/src/kernels/cuda/native_mtp_q8_projection/decode_schedule.rs
run fmt cargo fmt --all --check
run tests just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run host just with-lld cargo build --release -p xtask
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
    --target-dir "$RT/tmp/target-mtpdec-nvptx"
cp "$RT/tmp/target-mtpdec-nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$G/probes.ptx"
# Same postprocessing as RT/inputs/headbundle2.sh.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$G/probes.ptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$G/xtask"
run ptxas ptxas -arch=sm_120a -v "$G/probes.ptx" -o "$G/probes.cubin"
run resources cuobjdump --dump-resource-usage "$G/probes.cubin"
printf 'MTPDEC_GATES_PASS\n'
