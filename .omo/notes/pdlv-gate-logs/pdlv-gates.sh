#!/usr/bin/env bash
# CPU/compiler-only gates for MESH_SPECIALIZE_PDL=off|draft|verify|all on HEAD e8d8d08e57
# + pdl2.patch + pdlv.patch (RT/tmp/pdlv-full.patch is the combined diff from HEAD).
# Never acquires the GPU lock or creates a CUDA context. Run on Carrack.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-pdlv" TMPDIR="$RT/tmp"
SRC=$RT/helper-pdlv
BASE=$RT/helper-pdlv-base
OUT=$RT/helper-pdlv-gates
exec 8>/tmp/mesh-specialize-build.lock
flock 8
mkdir -p "$OUT"
gate() {
    local name=$1
    shift
    printf 'START %s %s\n' "$name" "$(date -Is)"
    "$@" > "$OUT/$name.log" 2>&1
    printf 'PASS %s %s\n' "$name" "$(date -Is)"
}
ptx() { # tree out
    (cd "$1" && mkdir -p target/specialize &&
        RUSTC="$TC/bin/rustc" RUSTC_WRAPPER='' RUSTFLAGS='-Ctarget-cpu=sm_120a' "$TC/bin/cargo" build \
            --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda \
            -Zbuild-std=core --release --target-dir target/specialize/nvptx)
    cp "$1/target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$2"
    perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$2"
}
cd "$SRC"
gate fmt just with-lld cargo fmt --all --check
gate test just with-lld cargo test -p mesh-specialize --lib
gate clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
gate tools just with-lld cargo build --release -p xtask
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
gate ptx ptx "$SRC" "$OUT/probes.ptx"
cat "$SRC/ARCHIVE_REVISION" > "$OUT/SOURCE_REVISION"
echo "patches=.omo/notes/pdl2.patch+.omo/notes/pdlv.patch combined_sha256=$(sha256sum "$RT/tmp/pdlv-full.patch" | cut -d' ' -f1)" >> "$OUT/SOURCE_REVISION"
gate ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/probes.ptx" -o "$OUT/probes.cubin"
# HEAD baseline PTX/ptxas from the unpatched archive, same compiler and rewrites.
mkdir -p "$OUT/head"
gate head-ptx ptx "$BASE" "$OUT/head/probes.ptx"
gate head-ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/head/probes.ptx" -o "$OUT/head/probes.cubin"
gate resources python3 "$OUT/resource-compare.py" "$OUT/head-ptxas.log" "$OUT/ptxas.log"
gate order python3 "$OUT/pdl-order.py" "$OUT/probes.ptx" "$SRC/crates/mesh-specialize/src/kernels/pdl.rs"
(cd "$OUT" && sha256sum xtask probes.ptx probes.cubin SOURCE_REVISION > SHA256SUMS)
cat "$OUT/SHA256SUMS"
printf 'PDLV_GATES_PASS\n'
