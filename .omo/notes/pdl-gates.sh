#!/usr/bin/env bash
# CPU/compiler-only gates. Never acquire the GPU lock or launch a CUDA context.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-pdl" TMPDIR="$RT/tmp"
cd "$RT/helper-pdl"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
OUT="$RT/helper-pdl-gates"
mkdir -p "$OUT" target/specialize
gate() {
    local name=$1
    shift
    printf 'START %s\n' "$name"
    "$@" > "$OUT/$name.log" 2>&1
    printf 'PASS %s\n' "$name"
}
gate fmt just with-lld cargo fmt --all --check
gate test just with-lld cargo test -p mesh-specialize --lib
gate check just with-lld cargo check -p mesh-specialize
gate clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
# no-console-print is blocked by pre-existing archived evidence
# KNOWLEDGE/evidence/selected-recurrence-reference-20261017/originals/main.rs; not run.
gate tools just with-lld cargo build --release -p xtask
gate ptx just --working-directory "$PWD" --justfile .omo/notes/pdl-ptx.just build "$TC" "$OUT"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
gate ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/probes.ptx" -o "$OUT/probes.cubin"
sha256sum "$OUT/xtask" "$OUT/probes.ptx" "$OUT/probes.cubin"
printf 'PDL_GATES_PASS\n'
