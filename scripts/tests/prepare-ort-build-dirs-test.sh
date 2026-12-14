#!/usr/bin/env bash
# scripts/prepare-ort-build-dirs.sh creates the directories the ONNX Runtime
# build script writes into, for every profile and target directory in use.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/prepare-ort-build-dirs.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fail=0

expect_dirs() { # <target dir> <profile...>
    local target="$1"
    shift
    local profile
    for profile in "$@"; do
        for directory in \
            "$target/$profile" \
            "$target/$profile/examples" \
            "$target/$profile/deps" \
            "$target/$profile/build/examples" \
            "$target/$profile/build/deps"; do
            [[ -d "$directory" ]] || { echo "FAIL: $directory was not created" >&2; fail=1; }
        done
    done
}

# The default profiles cover the debug test build and the release build.
CARGO_TARGET_DIR="$work/default" "$script"
expect_dirs "$work/default" debug release

# An explicitly named profile creates only that profile.
CARGO_TARGET_DIR="$work/named" "$script" debug
expect_dirs "$work/named" debug
[[ -d "$work/named/release/examples" ]] &&
    { echo "FAIL: a named profile created an unnamed one" >&2; fail=1; }

# A `--target <triple>` build nests its profile directories under the triple.
mkdir -p "$work/cross/aarch64-pc-windows-msvc"
CARGO_TARGET_DIR="$work/cross" "$script" release
expect_dirs "$work/cross/aarch64-pc-windows-msvc" release
expect_dirs "$work/cross" release
[[ -d "$work/cross/aarch64-pc-windows-msvc/aarch64-pc-windows-msvc" ]] &&
    { echo "FAIL: the target directory was treated as a triple" >&2; fail=1; }

# A relative target directory is resolved against the repository, as Cargo does.
(
    cd "$work"
    CARGO_TARGET_DIR=relative "$script" debug
)
expect_dirs "$work/relative" debug

# Outside GitHub Actions the script leaves the environment alone.
github_env="$work/github-env"
: >"$github_env"
RUNNER_OS=Linux RUNNER_TEMP="$work/temp" GITHUB_ENV="$github_env" CARGO_TARGET_DIR="$work/env" "$script" >/dev/null
[[ -s "$github_env" ]] && { echo "FAIL: a non-Windows runner wrote a cache override" >&2; fail=1; }
GITHUB_ENV="" CARGO_TARGET_DIR="$work/env" "$script" >/dev/null

exit "$fail"
