#!/usr/bin/env bash
# A successful npm build without the docs index must fail the website gate.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/scripts" "$work/mesh/docs-site" "$work/bin"
cp "$root/scripts/ci-website.sh" "$work/scripts/"
cat >"$work/bin/npm" <<'EOF'
#!/bin/sh
if [ "$1 $2" = 'run build' ]; then
    mkdir -p out
    echo page >out/index.html
fi
if [ "$1 $2" = 'run check:static-assets' ]; then
    if [ -f out/bad-assets ]; then
        echo 'asset validation failed' >&2
        exit 1
    fi
    touch out/assets-checked
fi
EOF
chmod +x "$work/bin/npm"
if PATH="$work/bin:$PATH" "$work/scripts/ci-website.sh" >"$work/output" 2>&1; then
    echo "accepted a website without its docs index" >&2
    exit 1
fi
grep -q 'did not produce the home page and docs index' "$work/output"
mkdir -p "$work/mesh/docs-site/out/docs"
echo roster >"$work/mesh/docs-site/out/docs/index.html"
PATH="$work/bin:$PATH" "$work/scripts/ci-website.sh"
test -f "$work/mesh/docs-site/out/assets-checked"
touch "$work/mesh/docs-site/out/bad-assets"
if PATH="$work/bin:$PATH" "$work/scripts/ci-website.sh" >"$work/output" 2>&1; then
    echo "accepted a website with invalid assets" >&2
    exit 1
fi
grep -q 'asset validation failed' "$work/output"
echo 'website gate: ok'
