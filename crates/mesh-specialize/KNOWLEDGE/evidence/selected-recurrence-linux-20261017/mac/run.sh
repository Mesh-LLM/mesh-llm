#!/usr/bin/env bash
set -uo pipefail
root=/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/selected-cpu-qualification-20261017.UdJqjc
exec > >(tee -a "$root/commands.log") 2>&1
set -x
export MACOSX_DEPLOYMENT_TARGET=26.0
export CARGO_TARGET_DIR="$root/target"
just with-lld cargo build --offline --manifest-path "$root/Cargo.toml" > "$root/build-final.log" 2>&1
code=$?
printf 'build_final_exit=%s\n' "$code" >> "$root/exit-codes.txt"
if [ "$code" -ne 0 ]; then exit "$code"; fi
just with-lld cargo run --offline --manifest-path "$root/Cargo.toml" -- negative "$root" > "$root/negative.log" 2>&1
code=$?
printf 'negative_exit=%s\n' "$code" >> "$root/exit-codes.txt"
if [ "$code" -ne 0 ]; then exit "$code"; fi
just with-lld cargo run --offline --manifest-path "$root/Cargo.toml" -- qualify "$root" > "$root/qualification.log" 2>&1
code=$?
printf 'qualification_exit=%s\n' "$code" >> "$root/exit-codes.txt"
exit "$code"
