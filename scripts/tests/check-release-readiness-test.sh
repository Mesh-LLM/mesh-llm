#!/usr/bin/env bash

set -euo pipefail

scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
export GITHUB_OUTPUT="$tmp/outputs"
# The stubs fail when these are set, so only the cases below may set them.
unset GIT_DOWN HTTP_ERROR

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
write_catalog() {
    echo "{\"schema_version\":2,\"release_version\":\"0.80.11\",\"artifacts\":[$1]}" >"$CATALOG_DIR/native-runtimes.json"
    (cd "$CATALOG_DIR" && sha256sum native-runtimes.json >native-runtimes.json.sha256)
}
artifact='{"id":"linux-cpu","skippy_abi":"0.2.1","platform":{"os":"linux","arch":"x86_64"},"backend":{"kind":"cpu"},
    "url":"https://example.invalid/cpu.tar.gz","sha256":"'"$(printf cpu | sha256sum | cut -d ' ' -f 1)"'"}'
write_catalog "$artifact"
cat >"$tmp/bin/git" <<'STUB'
#!/usr/bin/env bash
[[ "$1 $2" == "ls-remote https://github.com/Mesh-LLM/skippy" ]] || exit 1
[[ -z "${GIT_DOWN:-}" ]] || { echo "fatal: unable to access" >&2; exit 128; }
printf '%s\trefs/tags/v0.80.11\n' "$TAG_SHA"
STUB
cat >"$tmp/bin/curl" <<'STUB'
#!/usr/bin/env bash
while (($# > 1)); do
    [[ "$1" != --output ]] || out="$2"
    shift
done
[[ "$1" == https://github.com/Mesh-LLM/skippy/releases/download/v0.80.11/* ]] || exit 1
[[ -n "${HTTP_ERROR:-}" ]] || cp "$CATALOG_DIR/${1##*/}" "$out" 2>/dev/null || HTTP_ERROR=404
printf '%s' "${HTTP_ERROR:-200}"
[[ -z "${HTTP_ERROR:-}" ]] || { echo "curl: (22) $HTTP_ERROR" >&2; exit 22; }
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
expect_reported() {
    local advice="$1"
    : > "$GITHUB_OUTPUT"
    if "$script" v0.81.0 false > "$tmp/log" 2>&1; then
        echo "Stable release passed readiness although $2" >&2
        exit 1
    fi
    grep -q "^::error::Not release-ready: .*$advice" "$tmp/log"
    test ! -s "$GITHUB_OUTPUT"

    "$script" v0.81.0-rc.1 false > "$tmp/log" 2>&1
    grep -q "^::warning::Not release-ready: .*$advice" "$tmp/log"
    grep -qxF prerelease=true "$GITHUB_OUTPUT"

    : > "$GITHUB_OUTPUT"
    "$script" v0.81.0 true > "$tmp/log" 2>&1
    grep -q "^::warning::Not release-ready: .*$advice" "$tmp/log"
    grep -qxF tag=v0.81.0 "$GITHUB_OUTPUT"
}
pin='Pin a published Skippy release'
TAG_SHA=cccccccccccccccccccccccccccccccccccccccc
expect_reported "$pin" "the pinned commit is not the Skippy release"
TAG_SHA="$PIN_SHA"
for bad in '{}' "$artifact,{}" "${artifact/url/no-url}" "${artifact/sha256/no-sha256}"; do
    write_catalog "$bad"
    expect_reported "$pin" "a host cannot pick or download a catalog entry: $bad"
done
rm "$CATALOG_DIR/native-runtimes.json"
expect_reported "$pin" "the Skippy release has no runtime catalog"

# An error on the way to GitHub says nothing about the pin.
write_catalog "$artifact"
GIT_DOWN=1 expect_reported 'Rerun this job' "GitHub refused the tag lookup"
HTTP_ERROR=403 expect_reported 'Rerun this job' "GitHub refused the catalog download"
