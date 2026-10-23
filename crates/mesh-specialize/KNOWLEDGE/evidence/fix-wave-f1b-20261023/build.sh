#!/usr/bin/env bash
# usage: build.sh ROOT  (ROOT/src = checkout of the integration branch, ROOT/source.tar.gz = its archive)
# TEST_FILTERS='a b c' overrides the cargo test name filters for the new flags.
set -Eeuo pipefail
R=$(cd "$1" && pwd)
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
cd "$R/src"
exec >"$R/build.console.log" 2>&1
trap 'rc=$?; printf "BUILD_EXIT=%s\n" "$rc"; printf "%s\n" "$rc" > "$R/build.exit"' EXIT
exec 9>/tmp/mesh-specialize-build.lock
flock 9
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
N="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin"
systemd-run --user --scope -p MemoryMax=40G bash -c "set -e
cargo build --release -p xtask
RUSTC='$N/rustc' RUSTC_WRAPPER= RUSTFLAGS='-Ctarget-cpu=sm_120a' '$N/cargo' build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release --target-dir target/specialize/nvptx
cp target/specialize/nvptx/nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.ptx target/specialize/probes.ptx
perl -0pi -e 's/(\.entry nvfp4_a4_(?:swiglu|linear_add)_prefill_tma_ws\([^)]*\))/\$1\n.maxnreg 168/g' target/specialize/probes.ptx
cargo test -p mesh-specialize --lib -- ${TEST_FILTERS:-mtp_session_reuse kv_fp8_verify_mma verify_attention_mma speculation split_attention verify_down_add launch_profile}"
mkdir -p "$R/bundle"
cp target/release/xtask target/specialize/probes.ptx "$R/bundle/"
sha256sum "$R/source.tar.gz" "$R/bundle/xtask" "$R/bundle/probes.ptx" > "$R/bundle/hashes.txt"
ptxas --gpu-name sm_120a --verbose "$R/bundle/probes.ptx" --output-file "$R/bundle/probes.cubin" > "$R/ptxas.txt" 2>&1
