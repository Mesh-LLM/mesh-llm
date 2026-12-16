#!/usr/bin/env bash
# Keep the Skippy main-branch dependency pin and its resolved lockfile on one commit.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/scripts"
cp "$root/scripts/skippy-pin.sh" "$work/scripts/"
cp "$root/Cargo.toml" "$work/Cargo.toml"
if grep -q '^skippy-ffi = .*rev =' "$work/Cargo.toml"; then
    # CI overrides change the working manifest and lockfile, not the committed pin.
    git -C "$root" show HEAD:Cargo.toml >"$work/Cargo.toml"
    git -C "$root" show HEAD:Cargo.lock >"$work/Cargo.lock"
elif [[ -f "$root/.cargo/skippy-local.toml" && -f "$root/.cargo/skippy-pinned.lock" ]]; then
    cp "$root/.cargo/skippy-pinned.lock" "$work/Cargo.lock"
else
    cp "$root/Cargo.lock" "$work/Cargo.lock"
fi
read -r url rev version <<<"$("$work/scripts/skippy-pin.sh")"
[[ "$url" == "https://github.com/Mesh-LLM/skippy" ]]
[[ "$rev" =~ ^[0-9a-f]{40}$ ]]
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
count="$(awk -v url="$url" -v version="$version" '
    /^(hf_hub|skippy-[a-z-]+) = \{/ {
        if (index($0, "git = \"" url "\"") == 0 ||
            index($0, "branch = \"main\"") == 0 ||
            index($0, "version =") != 0 ||
            index($0, "rev =") != 0) exit 1
        count++
    }
    END { print count }
' "$work/Cargo.toml")"
[[ "$count" == 28 ]]
grep -Fq "name = \"skippy-ffi\"" "$work/Cargo.lock"
grep -Fq "version = \"$version\"" "$work/Cargo.lock"
grep -Fq "source = \"git+$url?branch=main#$rev\"" "$work/Cargo.lock"
echo "skippy pin: ok ($count crates at $version, $rev)"
