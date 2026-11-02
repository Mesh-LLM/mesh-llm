#!/usr/bin/env bash
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly-2026-09-25
export CARGO_TARGET_DIR="$RT/tmp/target-mtpfc" TMPDIR="$RT/tmp"
cd "$RT/helper-mtpfc"
exec 8>/tmp/mesh-specialize-build.lock
flock 8
OUT="$RT/helper-mtpfc-gates"
mkdir -p "$OUT" target/specialize
gate() {
    local name=$1
    shift
    printf 'START %s\n' "$name"
    "$@" > "$OUT/$name.log" 2>&1
    printf 'PASS %s\n' "$name"
}
if [[ ${1:-all} == all ]]; then
    gate fmt cargo fmt --all --check
    gate test just with-lld cargo test -p mesh-specialize --lib
    gate check just with-lld cargo check -p mesh-specialize
    gate clippy just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings
fi
if [[ ${1:-all} != ptx && ${1:-all} != assemble ]]; then
    gate no-console just no-console-print
fi
if [[ ${1:-all} != assemble ]]; then
    gate tools just with-lld cargo build --release -p xtask
fi
# Same compiler/architecture and postprocessing as inputs/headbundle2.sh.
# This recipe's explicit target directory stays inside our owned archive.
gate ptx just --working-directory "$PWD" --justfile .omo/notes/mtpfc-ptx.just build "$TC" "$OUT"
cp "$CARGO_TARGET_DIR/release/xtask" "$OUT/xtask"
gate ptxas ptxas -arch=sm_120a -v --warn-on-spills "$OUT/probes.ptx" -o "$OUT/probes.cubin"
sha256sum "$OUT/xtask" "$OUT/probes.ptx" "$OUT/probes.cubin"
printf 'MTPFC_GATES_PASS\n'
