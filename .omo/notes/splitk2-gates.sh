#!/usr/bin/env bash
# CPU-only helper gates for the FP8 prefill Q|K|V split-K candidate. Never initializes CUDA or
# takes the GPU lock. Source: RT/helper-splitk2 (fresh e7f863fe14 archive + splitk.patch).
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-splitk2
OUT=$RT/helper-splitk2-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-splitk2
mkdir -p "$OUT"
rm -f "$OUT/status.txt"
cd "$SRC"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
run() {
    local name=$1
    shift
    printf 'SPLITK_GATE_START %s\n' "$name"
    if "$@" > "$OUT/$name.log" 2>&1; then
        printf '%s=0\n' "$name" >> "$OUT/status.txt"
        printf 'SPLITK_GATE_PASS %s\n' "$name"
    else
        local status=$?
        printf '%s=%s\n' "$name" "$status" >> "$OUT/status.txt"
        printf 'SPLITK_GATE_FAIL %s exit=%s\n' "$name" "$status"
        return "$status"
    fi
}
run fmt cargo fmt --all --check
run test just with-lld cargo test -p mesh-specialize --lib
run clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
run build just with-lld cargo build --release -p xtask
# Absolute-toolchain PTX recipe from RT/inputs/headbundle2.sh, owned target dir.
run ptx env RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes-raw.ptx"
cp "$OUT/probes-raw.ptx" "$OUT/probes.ptx"
# headbundle2.sh register caps, applied to the shipped PTX.
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
run ptx-export "$OUT/xtask" specialize parity-ptx --ptx "$OUT/probes.ptx" --output "$OUT/prepared"
run ptxas ptxas -arch=sm_120a -v "$OUT/prepared/transformed.ptx" -o "$OUT/probes.cubin"
# Changed and new entries: zero stack, spill stores and spill loads.
awk '
    /Function properties for / {
        name=$NF
        selected=(name ~ /^fp8_gemm_tail_(triple_)?(partial|reduce)$/)
    }
    selected && /bytes stack frame/ {
        count++
        print name ": " $0
        if ($1 != 0 || $5 != 0 || $9 != 0) failed=1
    }
    selected && /Used [0-9]+ registers/ { print name ": " $0 }
    END { if (count != 4 || failed) exit 1 }
' "$OUT/ptxas.log" > "$OUT/candidate-resources.txt"
cp "$SRC/SOURCE_REVISION" "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx prepared/transformed.ptx probes.cubin SOURCE_REVISION > SHA256SUMS)
printf 'SPLITK_GATES_PASS\n'
