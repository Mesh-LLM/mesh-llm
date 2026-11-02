#!/usr/bin/env bash
# CPU-only helper gates for readchain.patch. No CUDA context, no GPU lock.
# RT/helper-readchain: fresh `git archive` of HEAD 2094d80696 + readchain.patch.
# RT/helper-readchain-head: the same archive unpatched, built into the HEAD
# comparison bundle RT/helper-readchain-head-bundle.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-readchain
export CUDA_VISIBLE_DEVICES=''
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local out=$1 name=$2
    shift 2
    printf 'READCHAIN_GATE_START %s\n' "$name"
    if "$@" > "$out/$name.log" 2>&1; then
        printf 'READCHAIN_GATE_PASS %s\n' "$name" | tee -a "$out/status.log"
    else
        local status=$?
        printf 'READCHAIN_GATE_FAIL %s exit=%s\n' "$name" "$status" | tee -a "$out/status.log"
        return "$status"
    fi
}
package() { # src out
    local src=$1 out=$2
    cd "$src"
    run "$out" build just with-lld cargo build --release -p xtask
    # Absolute-toolchain PTX recipe and launch-constraint packaging from RT/inputs/headbundle2.sh.
    run "$out" ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
        "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
        --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx"
    cp "$CARGO_TARGET_DIR/release/xtask" "$out/xtask"
    cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$out/probes.ptx"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$out/probes.ptx"
    cp "$src/SOURCE_REVISION" "$out/SOURCE_REVISION"
    (cd "$out" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
}

OUT=$RT/helper-readchain-gates
mkdir -p "$OUT"
cd "$RT/helper-readchain"
run "$OUT" fmt cargo fmt --all --check
run "$OUT" test just with-lld cargo test -p mesh-specialize --lib
run "$OUT" clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
package "$RT/helper-readchain" "$OUT"
printf 'READCHAIN_GATES_PASS\n' | tee -a "$OUT/status.log"

HEAD_OUT=$RT/helper-readchain-head-bundle
mkdir -p "$HEAD_OUT"
package "$RT/helper-readchain-head" "$HEAD_OUT"
printf 'READCHAIN_HEAD_BUNDLE_PASS\n' | tee -a "$HEAD_OUT/status.log"
