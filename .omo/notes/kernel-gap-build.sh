#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-kernel-gap
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-kernel-gap
mkdir -p .omo/kernel-gap-build
exec 9>/tmp/mesh-specialize-build.lock
flock 9
cargo fmt -p mesh-specialize -p xtask
rustfmt --edition 2024 crates/mesh-specialize/kernels/nvptx/a16_verify/gap_attention.rs crates/mesh-specialize/kernels/nvptx/a16_verify/gap_gdn.rs
TC="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu"
RUSTC="$TC/bin/rustc" RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' just with-lld cargo build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir "$CARGO_TARGET_DIR/nvptx" > .omo/kernel-gap-build/ptx.log 2>&1
cp "$CARGO_TARGET_DIR/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx" .omo/kernel-gap-build/probes.ptx
ptxas -arch=sm_120a -v .omo/kernel-gap-build/probes.ptx -o .omo/kernel-gap-build/probes.cubin > .omo/kernel-gap-build/ptxas.log 2>&1
just with-lld cargo build -p xtask > .omo/kernel-gap-build/xtask.log 2>&1
cargo fmt -p mesh-specialize -p xtask --check > .omo/kernel-gap-build/fmt.log 2>&1
just with-lld cargo clippy -p mesh-specialize --all-targets -- -D warnings > .omo/kernel-gap-build/clippy.log 2>&1
printf 'KERNEL_GAP_BUILD_PASS\n'
