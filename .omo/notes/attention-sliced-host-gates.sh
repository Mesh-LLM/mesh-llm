#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
OUT="$ROOT/tmp/attention-sliced-worker-host-gates-reflow"
mkdir "$OUT"
exec 8>/tmp/mesh-specialize-build.lock
flock -w 86400 8
export PATH="$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin:/usr/local/bin:/usr/bin:/bin"
export CARGO_TARGET_DIR="$ROOT/tmp/attention-sliced-host-target" TMPDIR="$ROOT/tmp"
cd "$ROOT/attention-sliced-candidate"
rustc --version > "$OUT/toolchain.log"
rustfmt --version >> "$OUT/toolchain.log"
rustfmt --edition 2024 --check crates/mesh-specialize/src/kernels/cuda/stream_forward/{attention_projections,fp8_prefill_sliced,layers,prefill_fused_quant}.rs > "$OUT/fmt.log" 2>&1
printf 'ATTENTION_FMT_OK\n'
cargo check -p mesh-specialize > "$OUT/check.log" 2>&1
printf 'ATTENTION_CHECK_OK\n'
cargo clippy -p mesh-specialize --all-targets -- -D warnings > "$OUT/clippy.log" 2>&1
printf 'ATTENTION_CLIPPY_OK\n'
cargo test -p mesh-specialize --lib > "$OUT/tests.log" 2>&1
printf 'ATTENTION_TESTS_OK\n'
