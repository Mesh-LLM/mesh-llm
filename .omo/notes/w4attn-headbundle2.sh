#!/usr/bin/env bash
set -uo pipefail
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25 TMPDIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-headbundle
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-tree-28ec6ba284; exec 8>/tmp/mesh-specialize-build.lock; flock 8
mkdir -p /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284 target/specialize
just with-lld cargo build --release -p xtask > /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/build.log 2>&1; b=$?
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' "$TC/bin/cargo" build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx > /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/ptx.log 2>&1; p=$?
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/probes.ptx
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/$1\n.maxnreg 168/g; s/(\.entry fp8_a16_shared_tokens_r80\([^)]*\))/$1\n.maxnreg 80/g' /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/probes.ptx
cp $CARGO_TARGET_DIR/release/xtask /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/xtask
echo "28ec6ba284e68376a0c926fd300faa3a834ba72e" > /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/SOURCE_REVISION
(cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284 && sha256sum xtask probes.ptx SOURCE_REVISION > SHA256SUMS)
echo "HEADBUNDLE build=$b ptx=$p"; cat /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-bundle-28ec6ba284/SHA256SUMS
