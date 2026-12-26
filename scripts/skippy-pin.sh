#!/usr/bin/env bash
# Print the Skippy repository, resolved commit and Skippy package version.
# The root Cargo.toml tracks Skippy's main branch; Cargo.lock records the
# resolved commit and package version used for native-runtime builds.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
manifest="$REPO_ROOT/Cargo.toml"
lock="$REPO_ROOT/Cargo.lock"
# While a local checkout override is active, Cargo rewrites Cargo.lock to the
# checkout; the saved copy still names the committed pin.
if [[ -f "$REPO_ROOT/.cargo/skippy-local.toml" && -f "$REPO_ROOT/.cargo/skippy-pinned.lock" ]]; then
    lock="$REPO_ROOT/.cargo/skippy-pinned.lock"
fi

pin_url="$(sed -n 's/^skippy-ffi = .*git = "\([^"]*\)".*/\1/p' "$manifest")"
[[ -n "$pin_url" ]] || {
    echo "skippy-ffi in Cargo.toml must depend on a Skippy git repository" >&2
    exit 1
}
awk -v url="$pin_url" '
    /^(hf_hub|skippy-[a-z-]+) = \{/ {
        if (index($0, "git = \"" url "\"") == 0) exit 1
        if (index($0, "branch = \"main\"") == 0 && $0 !~ /rev = "[0-9a-f]+"/) exit 1
        count++
    }
    END { if (count == 0) exit 1 }
' "$manifest" || {
    echo "Skippy crates in Cargo.toml must track $pin_url at branch main" >&2
    exit 1
}

pin_line="$(awk '
    /^name = "/ { value=$0; sub(/^name = "/, "", value); sub(/"$/, "", value); name=value }
    /^version = "/ { value=$0; sub(/^version = "/, "", value); sub(/"$/, "", value); version=value }
    /^source = "/ {
        value=$0; sub(/^source = "/, "", value); sub(/"$/, "", value)
        if (name == "skippy-ffi") { print version "\t" value; exit }
    }
' "$lock")"
[[ -n "$pin_line" ]] || {
    echo "Cargo.lock has no resolved skippy-ffi package" >&2
    exit 1
}
IFS=$'\t' read -r pin_version pin_source <<<"$pin_line"
[[ "$pin_source" == "git+$pin_url?"*"#"* ]] || {
    echo "Cargo.lock skippy-ffi must come from $pin_url" >&2
    exit 1
}
pin_rev="${pin_source##*#}"
[[ "$pin_rev" =~ ^[0-9a-f]{40}$ ]] || {
    echo "Cargo.lock has no full skippy-ffi commit" >&2
    exit 1
}
[[ "$pin_version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || {
    echo "Cargo.lock has no Skippy package version for skippy-ffi" >&2
    exit 1
}
printf '%s %s %s\n' "$pin_url" "$pin_rev" "$pin_version"
