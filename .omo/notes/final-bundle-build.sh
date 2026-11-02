#!/usr/bin/env bash
# Final parity bundle: xtask + PTX from a fresh `git archive` of local HEAD (recipe = RT/inputs/headbundle2.sh).
# CPU only. Holds /tmp/mesh-specialize-build.lock around cargo. Never touches the GPU.
set -uo pipefail
REV=42800f62786b2b915dad2aac1e62afd3f611b398; SHORT=${REV:0:10}
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TREE=$RT/final-tree-$SHORT/tree; OUT=$RT/final-bundle-$SHORT
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25 TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-final-$SHORT
mkdir "$OUT" || exit 2
cd "$TREE"; exec 8>/tmp/mesh-specialize-build.lock; flock 8
echo "BUILD_START $(date -Is)"
mkdir -p target/specialize
just with-lld cargo build --release -p xtask > "$OUT/build.log" 2>&1; b=$?
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx > "$OUT/ptx.log" 2>&1; p=$?
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
echo "$REV" > "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
echo "maxnreg_lines=$(grep -c '^\.maxnreg' "$OUT/probes.ptx")" | tee "$OUT/maxnreg.txt"
echo "HEADBUNDLE build=$b ptx=$p $(date -Is)"; cat "$OUT/SHA256SUMS"
echo FINAL_BUNDLE_END
