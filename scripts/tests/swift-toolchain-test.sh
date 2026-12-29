#!/usr/bin/env bash
# The Swift builds must use the same toolchain as rustup target add.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export HOME="$work" CARGO_TARGET_DIR="$work/target" SWIFT_TARGET_OUTPUT_DIR="$work/out"
mkdir -p "$work/bin" "$work/pinned"
export PATH="$work/bin:$PATH"

cat >"$work/bin/rustup" <<'STUB'
#!/bin/sh
case "$*" in
    'which rustc') echo "$HOME/pinned/rustc" ;;
    'target add '*) echo "$3" >"$HOME/target-added" ;;
    *) exit 1 ;;
esac
STUB
printf '#!/bin/sh\necho arm64\n' >"$work/bin/uname"
printf '#!/bin/sh\nexit 1\n' >"$work/bin/cargo"
cat >"$work/pinned/cargo" <<'STUB'
#!/bin/sh
set -eu
case "$1" in
    metadata) echo '{"name":"mesh-llm-ffi"}' ;;
    build)
        test "$RUSTC" = "$HOME/pinned/rustc"
        target=$(cat "$HOME/target-added")
        case " $* " in
            *" --target $target "*) ;;
            *) exit 1 ;;
        esac
        # Stop the macOS build before generating bindings or invoking Xcode.
        [ "$target" != aarch64-apple-darwin ] || exit 42
        mkdir -p "$CARGO_TARGET_DIR/$target/release"
        echo library >"$CARGO_TARGET_DIR/$target/release/libmeshllm_ffi.a"
        ;;
    *) exit 1 ;;
esac
STUB
chmod +x "$work/bin/"* "$work/pinned/cargo"
"$root/mesh/sdk/swift/scripts/build-xcframework.sh" --target aarch64-apple-ios
test -s "$SWIFT_TARGET_OUTPUT_DIR/aarch64-apple-ios/libmeshllm_ffi.a"
status=0
"$root/mesh/sdk/swift/scripts/build-host-macos-xcframework.sh" || status=$?
test "$status" = 42
echo 'Swift Rust toolchain selection: ok'
