#!/usr/bin/env bash
# Build and validate the public website before a pull request can merge.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root/mesh/docs-site"
npm ci
npm run test:website-data
npm run test:catalog-filters
npm run test:static-assets
npm run build
[[ -s "$root/mesh/docs-site/out/index.html" && -s "$root/mesh/docs-site/out/docs/index.html" ]] || {
    echo "website build did not produce the home page and docs index" >&2
    exit 1
}

node scripts/version-static-assets.mjs --check
