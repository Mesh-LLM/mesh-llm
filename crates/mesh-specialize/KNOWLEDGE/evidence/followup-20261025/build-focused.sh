#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: build-focused.sh ROOT}" && pwd)
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
exec 8>/tmp/mesh-specialize-build.lock
flock -n 8 || { printf 'BUILD busy-lock\n'; exit 2; }
cd "$ROOT/src"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
just specialize-tools-build
mkdir -p "$ROOT/bundle"
cp "${CARGO_TARGET_DIR:-target}/release/xtask" "$ROOT/bundle/xtask"
test -s "$ROOT/bundle/probes.ptx"
sha256sum "$ROOT/bundle/xtask" "$ROOT/bundle/probes.ptx" > "$ROOT/bundle/hashes.txt"
ptxas --gpu-name sm_120a --verbose "$ROOT/bundle/probes.ptx" \
    --output-file "$ROOT/bundle/probes.cubin" > "$ROOT/ptxas.txt" 2>&1
printf 'BUILD_COMPLETE\n'
