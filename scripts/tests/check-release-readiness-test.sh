#!/usr/bin/env bash

set -euo pipefail

scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export GITHUB_OUTPUT="$tmp/outputs"

# A checkout that pins Skippy 0.80.11, and stubs for what GitHub serves for it.
export PIN_SHA=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
export TAG_SHA="$PIN_SHA" CATALOG_DIR="$tmp/catalog"
mkdir -p "$tmp/repo/scripts" "$tmp/bin" "$CATALOG_DIR"
cp "$scripts"/{check-release-readiness,identify-packaging-skippy-release,skippy-pin}.sh "$tmp/repo/scripts/"
script="$tmp/repo/scripts/check-release-readiness.sh"
echo 'skippy-ffi = { git = "https://github.com/Mesh-LLM/skippy", branch = "main" }' >"$tmp/repo/Cargo.toml"
cat >"$tmp/repo/Cargo.lock" <<LOCK
name = "skippy-ffi"
version = "0.80.11"
source = "git+https://github.com/Mesh-LLM/skippy?branch=main#$PIN_SHA"
LOCK
echo '{"schema_version":2,"release_version":"0.80.11","artifacts":[{}]}' >"$CATALOG_DIR/native-runtimes.json"
(cd "$CATALOG_DIR" && sha256sum native-runtimes.json >native-runtimes.json.sha256)
cat >"$tmp/bin/git" <<'STUB'
#!/usr/bin/env bash
[[ "$1 $2" == "ls-remote https://github.com/Mesh-LLM/skippy" ]] || exit 1
printf '%s\trefs/tags/v0.80.11\n' "$TAG_SHA"
STUB
cat >"$tmp/bin/curl" <<'STUB'
#!/usr/bin/env bash
while (($# > 1)); do
    [[ "$1" != --output ]] || out="$2"
    shift
done
[[ "$1" == https://github.com/Mesh-LLM/skippy/releases/download/v0.80.11/* ]] || exit 1
cp "$CATALOG_DIR/${1##*/}" "$out" 2>/dev/null || { echo "curl: (22) 404" >&2; exit 22; }
STUB
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH"

"$script" v0.81.0 false > "$tmp/log"
test ! -s "$tmp/log"
diff -u <(printf '%s\n' tag=v0.81.0 version=0.81.0 prerelease=false) "$GITHUB_OUTPUT"

: > "$GITHUB_OUTPUT"
"$script" v0.81.0-rc.1 false > "$tmp/log"
test ! -s "$tmp/log"
diff -u <(printf '%s\n' tag=v0.81.0-rc.1 version=0.81.0-rc.1 prerelease=true) "$GITHUB_OUTPUT"

: > "$GITHUB_OUTPUT"
"$script" 0.81.0 true > "$tmp/log"
test ! -s "$tmp/log"
diff -u <(printf '%s\n' tag=v0.81.0 version=0.81.0 prerelease=false) "$GITHUB_OUTPUT"

: > "$GITHUB_OUTPUT"
if "$script" v0.81-rc.1 false > "$tmp/log" 2>&1; then
    echo "Invalid version unexpectedly passed readiness" >&2
    exit 1
fi
grep -q '^Invalid release version:' "$tmp/log"
test ! -s "$GITHUB_OUTPUT"

# Hosts download GPU runtimes from the pinned Skippy release. Without one, a
# stable release stops; prereleases and canaries only warn.
expect_unpublished_pin_reported() {
    : > "$GITHUB_OUTPUT"
    if "$script" v0.81.0 false > "$tmp/log" 2>&1; then
        echo "Stable release passed readiness although $1" >&2
        exit 1
    fi
    grep -q '^::error::Not release-ready: ' "$tmp/log"
    test ! -s "$GITHUB_OUTPUT"

    "$script" v0.81.0-rc.1 false > "$tmp/log" 2>&1
    grep -q '^::warning::Not release-ready: ' "$tmp/log"
    grep -qxF prerelease=true "$GITHUB_OUTPUT"

    : > "$GITHUB_OUTPUT"
    "$script" v0.81.0 true > "$tmp/log" 2>&1
    grep -q '^::warning::Not release-ready: ' "$tmp/log"
    grep -qxF tag=v0.81.0 "$GITHUB_OUTPUT"
}
TAG_SHA=cccccccccccccccccccccccccccccccccccccccc
expect_unpublished_pin_reported "the pinned commit is not the Skippy release"
TAG_SHA="$PIN_SHA"
rm "$CATALOG_DIR/native-runtimes.json"
expect_unpublished_pin_reported "the Skippy release has no runtime catalog"
