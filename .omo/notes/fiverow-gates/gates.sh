#!/usr/bin/env bash
# CPU-only helper gates in the fresh HEAD archive RT/helper-fiverow. No CUDA context,
# no GPU lock. Cargo runs under the shared build lock with owned target dirs.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-fiverow
OUT=$RT/helper-fiverow-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-fiverow
export CUDA_VISIBLE_DEVICES=''
cd "$SRC"
mkdir -p "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    printf 'FIVEROW_GATE_START %s\n' "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf 'FIVEROW_GATE_PASS %s\n' "$name" | tee -a "$OUT/status.log"
    else
        local status=$?
        printf 'FIVEROW_GATE_FAIL %s exit=%s\n' "$name" "$status" | tee -a "$OUT/status.log"
        return "$status"
    fi
}
run fmt cargo fmt --all --check
run device-fmt rustfmt --edition 2024 --config skip_children=true --check \
    crates/mesh-specialize/kernels/nvptx/a16_verify/fp8_w4v16.rs \
    crates/mesh-specialize/kernels/nvptx/a16_verify/extra_ptx.rs \
    crates/mesh-specialize/kernels/nvptx/a16_verify.rs
run test just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
# Absolute-toolchain PTX recipe and launch-constraint packaging from RT/inputs/headbundle2.sh.
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
# The driver's load-time transform, exported offline, is what ptxas assembles.
run parity-ptx "$OUT/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared"
run ptxas ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" -o "$OUT/probes.cubin"
awk '
    /Function properties for / { name = $NF; selected = (name ~ /^fp8_a16_small_t_w(4v16_segments|16s1|16s1_pair)$/) }
    selected && /bytes stack frame/ {
        count++; print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed = 1
    }
    /Compiling entry function/ { entry = $0 }
    /Used [0-9]+ registers/ && entry ~ /fp8_a16_small_t_w(4v16_segments|16s1|16s1_pair)'"'"'/ { print entry " :: " $0 }
    END { if (count != 3 || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
printf 'FIVEROW_GATE_PASS ptxas-no-spill\n' | tee -a "$OUT/status.log"
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin SOURCE_REVISION > SHA256SUMS)
printf 'FIVEROW_GATES_PASS\n' | tee -a "$OUT/status.log"
