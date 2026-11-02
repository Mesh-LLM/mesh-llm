#!/usr/bin/env bash
# Build an "ours" runtime bundle (xtask + probes.ptx + SOURCE_REVISION + SHA256SUMS) from a local
# `git archive` tarball of REV already copied to $RT/final-tree-$SHORT.tar. Same recipe as
# inputs/headbundle2.sh (release xtask, sm_120a nvptx, three .maxnreg caps), in its own target dir,
# under the build lock. Usage: bash build-bundle.sh <full-rev>
set -uo pipefail
REV=${1:?full revision}; SHORT=${REV:0:10}
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
TREE=$RT/final-tree-$SHORT; OUT=$RT/final-bundle-$SHORT
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25 TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-final-$SHORT
[[ -f $RT/final-tree-$SHORT.tar ]] || { echo "missing $RT/final-tree-$SHORT.tar"; exit 2; }
rm -rf "$TREE" "$OUT"; mkdir -p "$TREE" "$OUT"; tar xf "$RT/final-tree-$SHORT.tar" -C "$TREE"
cd "$TREE"; exec 8>/tmp/mesh-specialize-build.lock; flock 8
mkdir -p target/specialize
just with-lld cargo build --release -p xtask > "$OUT/build.log" 2>&1; b=$?
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx > "$OUT/ptx.log" 2>&1; p=$?
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
caps=$(grep -c '^\.maxnreg' "$OUT/probes.ptx")
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
echo "$REV" > "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
echo "FINALBUNDLE rev=$SHORT build=$b ptx=$p maxnreg_caps=$caps"; cat "$OUT/SHA256SUMS"
