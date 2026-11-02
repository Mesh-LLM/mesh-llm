#!/usr/bin/env bash
# CPU gates for MESH_SPECIALIZE_DEVICE_PROPOSAL (devprop.patch on HEAD e8d8d08e57).
# Tree RT/helper-devprop = fresh `git archive` of HEAD + devprop.patch. No GPU work.
# Usage: devprop-gates.sh [fmt|test|clippy|bundle|all]
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TREE=$RT/helper-devprop
OUT=$RT/helper-devprop-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-devprop
mkdir -p "$OUT"
cd "$TREE" || exit 2
exec 8>/tmp/mesh-specialize-build.lock
flock 8
what=${1:-all}
run() { # name, command...
    local name=$1; shift
    "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    echo "$name rc=$rc" | tee -a "$OUT/status.log"
    return $rc
}
rc=0
if [[ $what == fmt || $what == all ]]; then
    run fmt just with-lld cargo fmt --all --check || rc=1
fi
if [[ $what == test || $what == all ]]; then
    run test just with-lld cargo test -p mesh-specialize --lib || rc=1
fi
if [[ $what == clippy || $what == all ]]; then
    run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings || rc=1
fi
if [[ $what == bundle || $what == all ]]; then
    mkdir -p target/specialize
    run build just with-lld cargo build --release -p xtask || rc=1
    run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' \
        "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
        --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
        --target-dir target/specialize/nvptx || rc=1
    cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
    cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
    printf 'e8d8d08e578dc41bc3da1d9bd059a1f639ffb680 + devprop.patch sha256 %s\n' \
        "$(sha256sum "$RT/tmp/devprop.patch" | cut -d' ' -f1)" > "$OUT/SOURCE_REVISION"
    (cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
fi
echo "DEVPROP_GATES what=$what rc=$rc" | tee -a "$OUT/status.log"
exit $rc
