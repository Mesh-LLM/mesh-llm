#!/usr/bin/env bash
# Check glibc fallback and Windows target selection against a release fixture.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/mesh/scripts" "$work/bin"
cp "$root/scripts/fetch-skippy-runtime.sh" "$work/mesh/scripts/"
cat >"$work/mesh/scripts/skippy-pin.sh" <<'EOF'
#!/bin/sh
echo 'https://example.invalid/skippy.git deadbeef 0.80.3'
EOF
cat >"$work/bin/uname" <<'EOF'
#!/bin/sh
case "$1" in -s) echo "${TEST_OS:-Linux}" ;; -m) echo x86_64 ;; esac
EOF
cat >"$work/bin/git" <<'EOF'
#!/bin/sh
printf 'deadbeef\trefs/tags/v0.80.3\n'
EOF
cat >"$work/bin/getconf" <<'EOF'
#!/bin/sh
exit 1
EOF
cat >"$work/bin/curl" <<'EOF'
#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in -o) output="$2"; shift 2 ;; *) url="$1"; shift ;; esac
done
case "$url" in
    */native-runtimes.json) cp "$TEST_CATALOG" "$output" ;;
    */native-runtimes.json.sha256) cp "$TEST_CATALOG_SHA" "$output" ;;
    */windows-aarch64.tar.gz) cp "$TEST_ARM_ARCHIVE" "$output" ;;
    *) exit 1 ;;
esac
EOF
chmod +x "$work/mesh/scripts/"* "$work/bin/"*
cat >"$work/catalog.json" <<'EOF'
{"artifacts":[{"platform":{"os":"linux","arch":"x86_64","min_glibc":"2.28"},"backend":{"kind":"cpu"},"url":"https://example.invalid/runtime.tar.gz","sha256":"unused"}]}
EOF
shasum -a 256 "$work/catalog.json" >"$work/catalog.sha256"
export TEST_CATALOG="$work/catalog.json" TEST_CATALOG_SHA="$work/catalog.sha256"
if PATH="$work/bin:$PATH" "$work/mesh/scripts/fetch-skippy-runtime.sh" "$work/out" cpu >"$work/output" 2>&1; then
    echo "accepted a runtime without a glibc probe" >&2
    exit 1
else
    status=$?
fi
[[ "$status" == 3 ]]
grep -q 'package needs glibc 2.28' "$work/output"
echo 'skippy glibc fallback: ok'

mkdir -p "$work/package/native-runtimes/skippy-arm64"
echo '{"platform":{"os":"windows","arch":"aarch64"}}' >"$work/package/native-runtimes/skippy-arm64/manifest.json"
export TEST_ARM_ARCHIVE="$work/windows-aarch64.tar.gz"
tar -czf "$TEST_ARM_ARCHIVE" -C "$work/package" native-runtimes
archive_sha="$(shasum -a 256 "$TEST_ARM_ARCHIVE" | cut -d ' ' -f 1)"
cat >"$TEST_CATALOG" <<EOF
{"artifacts":[
  {"platform":{"os":"windows","arch":"x86_64"},"backend":{"kind":"cpu"},"url":"https://example.invalid/windows-x86_64.tar.gz","sha256":"unused"},
  {"platform":{"os":"windows","arch":"aarch64"},"backend":{"kind":"cpu"},"url":"https://example.invalid/windows-aarch64.tar.gz","sha256":"$archive_sha"}
]}
EOF
shasum -a 256 "$TEST_CATALOG" >"$TEST_CATALOG_SHA"
PATH="$work/bin:$PATH" TEST_OS=MINGW64_NT-10.0 "$work/mesh/scripts/fetch-skippy-runtime.sh" \
    "$work/out" cpu aarch64-pc-windows-msvc >"$work/output" 2>&1
cmp "$work/package/native-runtimes/skippy-arm64/manifest.json" "$work/out/skippy-arm64/manifest.json"
echo 'skippy Windows ARM64 download from x64 shell: ok'
