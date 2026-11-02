#!/usr/bin/env bash
# CPU-only iteration helper (no CUDA, no GPU lock): fresh HEAD archive + fp8ml.patch into
# RT/helper-fp8ml, then the NVPTX build and ptxas -v for the changed entries.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
SRC=$RT/helper-fp8ml
OUT=$RT/helper-fp8ml-iter
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
export TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-fp8ml
rm -rf "$SRC" "$OUT"
mkdir -p "$SRC" "$OUT"
tar -xzf "$RT/tmp/fp8ml-head.tar.gz" -C "$SRC"
(cd "$SRC" && patch -p1 --no-backup-if-mismatch < "$RT/tmp/fp8ml.patch" > "$OUT/apply.log")
printf '2094d80696a215f100433834fcff2a945f51d7a7 + fp8ml.patch sha256 %s\n' \
    "$(sha256sum "$RT/tmp/fp8ml.patch" | cut -d' ' -f1)" > "$SRC/SOURCE_REVISION"
cd "$SRC"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
    --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx" \
    > "$OUT/ptx.log" 2>&1 || { tail -60 "$OUT/ptx.log"; exit 1; }
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" "$OUT/probes.ptx"
# The loader transform for the producer entry (src/kernels/ptx_launch_bounds/fp8_mainloop.rs).
perl -0pi -e 's/(\.entry fp8_gemm_tail_partial_producer\([^)]*\))/$1\n.maxntid 288, 1, 1\n.maxnreg 168\n/' "$OUT/probes.ptx"
ptxas -arch=sm_120a -v "$OUT/probes.ptx" -o "$OUT/probes.cubin" > "$OUT/ptxas.log" 2>&1 || { tail -30 "$OUT/ptxas.log"; exit 1; }
awk '/Function properties for /{n=$NF} (n ~ /^fp8_gemm_tail_partial/ || n=="fp8_a8_prefill_tma_mxf8_t128r256") && (/bytes stack frame/||/Used [0-9]+ registers/){print n": "$0}' "$OUT/ptxas.log"
cuobjdump -sass -fun fp8_gemm_tail_partial_producer "$OUT/probes.cubin" > "$OUT/producer-sass.txt"
python3 $RT/helper-fp8ml-analysis/sass-census.py "$OUT/producer-sass.txt" | cut -c1-400
echo FP8ML_ITER_DONE
