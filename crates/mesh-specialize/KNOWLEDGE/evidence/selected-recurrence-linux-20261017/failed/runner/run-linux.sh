#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-20261017.PWBYYi
runner="$root/runner"
exec > "$root/execution.log" 2>&1
set -x
finish() {
    code=$?
    printf 'process_exit=%s\n' "$code" >> "$root/exit-codes.txt"
    sha256sum "$root/src/crates/mesh-specialize/reference/gdn_selected_recurrent.rs" "$runner/"{main.rs,admission.rs,comparison.rs,Cargo.toml,Cargo.lock} > "$root/source-driver-after.sha256"
    printf '%s\n' "$code" > "$root/completed.exit"
}
trap finish EXIT
export CUDA_VISIBLE_DEVICES=
export NVIDIA_VISIBLE_DEVICES=void
export CARGO_TARGET_DIR="$root/target"
export CARGO_BUILD_JOBS=2
export CARGO_NET_OFFLINE=true
export RUSTC_WRAPPER=
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS LD_PRELOAD LD_LIBRARY_PATH
cd "$root/src"
env | sort > "$root/execution.env"
rustc -vV > "$root/toolchain.txt"
cargo -V >> "$root/toolchain.txt"
just --version >> "$root/toolchain.txt"
scripts/cargo-linker --mesh-probe >> "$root/toolchain.txt" 2>&1
lscpu > "$root/cpu.txt"
ls -la /dev > "$root/private-devices.txt"
test ! -e /dev/nvidia0
test ! -e /dev/nvidiactl
test ! -e /dev/dri
sha256sum "$root/src/crates/mesh-specialize/reference/gdn_selected_recurrent.rs" "$runner/"{main.rs,admission.rs,comparison.rs,Cargo.toml,Cargo.lock} > "$root/source-driver-before.sha256"
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9
printf 'lock_acquired=%s\n' "$(date -Is)" > "$root/build-lock.txt"
run_step() {
    name=$1
    shift
    printf '%q ' "$@" >> "$root/argv.txt"
    printf '\n' >> "$root/argv.txt"
    set +e
    "$@" > "$root/$name.log" 2>&1
    code=$?
    set -e
    printf '%s_exit=%s\n' "$name" "$code" >> "$root/exit-codes.txt"
    return "$code"
}
run_step reference-tests just with-lld cargo test --offline --locked -p mesh-specialize --lib gdn_selected_recurrent_reference -- --test-threads=1
rg -q 'test result: ok\. 21 passed; 0 failed;' "$root/reference-tests.log"
run_step driver-build just with-lld cargo build --offline --locked --manifest-path "$runner/Cargo.toml"
sha256sum "$root/target/debug/qualify" > "$root/executable.sha256"
ldd "$root/target/debug/qualify" > "$root/executable.ldd"
run_step negative "$root/target/debug/qualify" negative "$runner"
run_step qualification "$root/target/debug/qualify" qualify "$runner"
