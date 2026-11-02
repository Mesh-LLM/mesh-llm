#!/usr/bin/env bash
# Helper-owned CPU build of the HEAD bundle for reattr-run.sh (no GPU).
# Tree: RT/helper-reattr (fresh `git archive HEAD` of e7f863fe14), bundle: RT/helper-reattr-gates.
# Mirrors RT/inputs/headbundle2.sh exactly except for paths.
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
REV=e7f863fe144c9a8e1fdb0fb124755c45efa0beda
TREE=$RT/helper-reattr
OUT=$RT/helper-reattr-gates
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25 TMPDIR=$RT/tmp CARGO_TARGET_DIR=$RT/tmp/target-reattr
cd "$TREE"; exec 8>/tmp/mesh-specialize-build.lock; flock 8
mkdir -p "$OUT" target/specialize
just with-lld cargo build --release -p xtask > "$OUT/build.log" 2>&1; b=$?
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx > "$OUT/ptx.log" 2>&1; p=$?
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx "$OUT/probes.ptx"
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' "$OUT/probes.ptx"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
echo "$REV" > "$OUT/SOURCE_REVISION"
(cd "$OUT" && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
echo "REATTR_HEADBUNDLE build=$b ptx=$p" | tee "$OUT/status.log"; cat "$OUT/SHA256SUMS"
[[ $b == 0 && $p == 0 ]]
