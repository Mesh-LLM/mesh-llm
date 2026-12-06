#!/usr/bin/env bash
# Build and validate the public website before a pull request can merge.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/mesh/docs-site"
npm ci
npm run test:website-data
npm run test:catalog-filters
npm run build
[[ -s "$root/mesh/docs-site/out/index.html" && -s "$root/mesh/docs-site/out/docs/index.html" ]] || {
    echo "website build did not produce the home page and docs index" >&2
    exit 1
}

# Every local stylesheet and script a page loads must carry a content hash,
# or a deploy can pair new HTML with a cached copy of the old asset.
if unversioned="$(grep -rnoE '(href|src)="/[^"?#]*\.(css|js)"' "$root/mesh/docs-site/out" \
    --include='*.html' --exclude-dir=_next --exclude-dir=_pagefind \
    | grep -vE '"/_(next|pagefind)/')"; then
    echo "website pages load unversioned local assets:" >&2
    echo "$unversioned" >&2
    exit 1
fi
