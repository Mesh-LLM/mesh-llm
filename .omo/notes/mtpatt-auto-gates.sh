#!/usr/bin/env bash
# Helper CPU gates + release bundle for the MTP attention auto selector. Cargo only, no GPU.
# Tree: git archive a8f0018ee2 + .omo/notes/mtpatt-auto.patch at $RT/helper-mtpatt-auto.
# Bundle recipe copied from RT/inputs/build-bundle.sh (release xtask, sm_120a nvptx, maxnreg caps).
set -uo pipefail
REV=a8f0018ee25074905a281e7deaed0c4c42a927ab
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
TREE=$RT/helper-mtpatt-auto; OUT=$RT/helper-mtpatt-auto-gates
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-mtpatt-auto
cd "$TREE"; exec 8>/tmp/mesh-specialize-build.lock; flock 8
mkdir -p "$OUT" target/specialize
run() {
    local name=$1; shift
    printf 'GATE_START %s\n' "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then printf 'GATE_PASS %s\n' "$name"
    else printf 'GATE_FAIL %s\n' "$name"; tail -40 "$OUT/$name.log"; exit 1; fi
}
run fmt cargo fmt --all --check
run test just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
caps=$(grep -c '^\.maxnreg' "$OUT/probes.ptx")
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
echo "$REV+mtpatt-auto.patch" > "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
echo "MTPATT_AUTO_GATES_PASS maxnreg_caps=$caps"; cat "$OUT/SHA256SUMS"
