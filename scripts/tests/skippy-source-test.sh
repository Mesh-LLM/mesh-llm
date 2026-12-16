#!/usr/bin/env bash
# A local checkout must override the pinned Skippy git source and restore it.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
work="$(cd "$work" && pwd -P)"

make_skippy_repo() { # make_skippy_repo <dir> <version>
    local dir="$1" version="$2"
    mkdir -p "$dir/crates/skippy-ffi/src" "$dir/crates/skippy-runtime/src"
    cat >"$dir/Cargo.toml" <<EOF
[workspace]
members = ["crates/*"]
resolver = "2"

[workspace.package]
version = "$version"
edition = "2024"
EOF
    cat >"$dir/crates/skippy-ffi/Cargo.toml" <<'EOF'
[package]
name = "skippy-ffi"
version.workspace = true
edition.workspace = true

[features]
dynamic-runtime = []
EOF
    echo 'pub fn ffi() {}' >"$dir/crates/skippy-ffi/src/lib.rs"
    cat >"$dir/crates/skippy-runtime/Cargo.toml" <<'EOF'
[package]
name = "skippy-runtime"
version.workspace = true
edition.workspace = true
EOF
    echo 'pub fn runtime() {}' >"$dir/crates/skippy-runtime/src/lib.rs"
    git init -q -b main "$dir"
    git -C "$dir" -c user.name=test -c user.email=test@example.invalid add .
    git -C "$dir" -c user.name=test -c user.email=test@example.invalid commit -qm initial
}

pin_repo="$work/skippy-pin-repo"
make_skippy_repo "$pin_repo" 0.80.0
fixture="$work/mesh"
checkout="$fixture/.deps/skippy"
mkdir -p "$fixture/scripts" "$fixture/.cargo" "$fixture/consumer/src"
cp "$root/scripts/skippy-pin.sh" "$root/scripts/skippy-source.sh" "$root/scripts/verify-skippy-source.sh" "$fixture/scripts/"
cat >"$fixture/Cargo.toml" <<EOF
[workspace]
members = ["consumer"]
resolver = "2"
exclude = [".deps"]

[workspace.package]
version = "0.1.0"

[workspace.dependencies]
skippy-ffi = { git = "file://$pin_repo", branch = "main", features = ["dynamic-runtime"] }
skippy-runtime = { git = "file://$pin_repo", branch = "main" }
EOF
cat >"$fixture/.cargo/config.toml" <<'EOF'
include = [{ path = "skippy-local.toml", optional = true }]
EOF
cat >"$fixture/consumer/Cargo.toml" <<'EOF'
[package]
name = "consumer"
version = "0.1.0"
edition = "2024"

[dependencies]
skippy-ffi.workspace = true
skippy-runtime.workspace = true
EOF
echo 'pub fn consumer() {}' >"$fixture/consumer/src/lib.rs"
(cd "$fixture" && cargo metadata --format-version 1 >/dev/null)
cp "$fixture/Cargo.toml" "$work/manifest.before"
cp "$fixture/Cargo.lock" "$work/lock.before"

make_skippy_repo "$checkout" 0.80.2

CARGO_NET_OFFLINE=true "$fixture/scripts/skippy-source.sh" "$checkout" >/dev/null
cmp "$fixture/Cargo.toml" "$work/manifest.before"
grep -q "^# checkout: $checkout$" "$fixture/.cargo/skippy-local.toml"
grep -q "^\[patch.\"file://$pin_repo\"\]$" "$fixture/.cargo/skippy-local.toml"
grep -Fq "skippy-ffi = { path = \"$checkout/crates/skippy-ffi\" }" "$fixture/.cargo/skippy-local.toml"
(cd "$fixture" && CARGO_NET_OFFLINE=true cargo metadata --format-version 1) |
    jq -e 'all(.packages[] | select(.name | startswith("skippy-")); .version == "0.80.2" and .source == null)' >/dev/null
rogue="$work/rogue/crates/skippy-runtime"
mkdir -p "$rogue/src"
sed -e 's/version.workspace = true/version = "0.80.2"/' -e 's/edition.workspace = true/edition = "2024"/' \
    "$checkout/crates/skippy-runtime/Cargo.toml" >"$rogue/Cargo.toml"
cp "$checkout/crates/skippy-runtime/src/lib.rs" "$rogue/src/lib.rs"
sed "s|$checkout/crates/skippy-runtime|$rogue|" "$fixture/.cargo/skippy-local.toml" >"$work/rogue-override"
cp "$fixture/.cargo/skippy-local.toml" "$work/good-override"
cp "$work/rogue-override" "$fixture/.cargo/skippy-local.toml"
if (cd "$fixture" && CARGO_NET_OFFLINE=true scripts/verify-skippy-source.sh "$checkout" >"$work/rogue-output" 2>&1); then
    echo "accepted a Skippy crate outside the selected checkout" >&2
    exit 1
fi
grep -q 'Cargo resolved a Skippy crate outside' "$work/rogue-output"
cp "$work/good-override" "$fixture/.cargo/skippy-local.toml"
"$fixture/scripts/skippy-source.sh" --pinned >/dev/null
cmp "$fixture/Cargo.toml" "$work/manifest.before"
cmp "$fixture/Cargo.lock" "$work/lock.before"
[[ ! -e "$fixture/.cargo/skippy-local.toml" ]]
[[ ! -e "$fixture/.cargo/skippy-pinned.lock" ]]
"$fixture/scripts/skippy-source.sh" --pinned >/dev/null
[[ "$(cat "$fixture/Cargo.lock")" == "$(cat "$work/lock.before")" ]]
# A backup left after removing the override must not shadow the working pin.
pinned="$("$fixture/scripts/skippy-pin.sh")"
old_sha=1111111111111111111111111111111111111111
sed "s/#$(git -C "$pin_repo" rev-parse HEAD)/#$old_sha/" "$work/lock.before" >"$fixture/.cargo/skippy-pinned.lock"
[[ "$("$fixture/scripts/skippy-pin.sh")" == "$pinned" ]]
mkdir -p "$work/windows-stubs"
cat >"$work/windows-stubs/uname" <<'EOF'
#!/bin/sh
echo MINGW64_NT-10.0
EOF
cat >"$work/windows-stubs/cygpath" <<'EOF'
#!/bin/sh
echo C:/mesh/.deps/skippy
EOF
cat >"$work/windows-stubs/cargo" <<'EOF'
#!/bin/sh
cat <<'JSON'
{"packages":[
  {"name":"skippy-ffi","source":null,"manifest_path":"C:\\mesh\\.deps\\skippy\\crates\\skippy-ffi\\Cargo.toml"},
  {"name":"skippy-runtime","source":null,"manifest_path":"C:\\mesh\\.deps\\skippy\\crates\\skippy-runtime\\Cargo.toml"}
]}
JSON
EOF
chmod +x "$work/windows-stubs/"*
PATH="$work/windows-stubs:$PATH" "$fixture/scripts/skippy-source.sh" "$checkout" >/dev/null
grep -Fq 'skippy-ffi = { path = "C:/mesh/.deps/skippy/crates/skippy-ffi" }' "$fixture/.cargo/skippy-local.toml"
"$fixture/scripts/skippy-source.sh" --pinned >/dev/null
echo 'skippy source: ok'
