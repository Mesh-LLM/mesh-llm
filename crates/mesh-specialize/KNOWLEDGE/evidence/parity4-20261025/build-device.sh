#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: build-device.sh ROOT}" && pwd)
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
exec 8>/tmp/mesh-specialize-build.lock
flock -n 8 || { printf 'DEVICE_BUILD_BUSY\n'; exit 2; }
cd "$ROOT/src"
just specialize-ptx
cp target/specialize/probes.ptx "$ROOT/bundle/probes.ptx"
printf 'DEVICE_BUILD_COMPLETE\n'
