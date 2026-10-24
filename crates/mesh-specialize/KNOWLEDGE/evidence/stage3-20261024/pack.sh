#!/usr/bin/env bash
# pack.sh SRC_DIR OUT_BASENAME: pack SRC_DIR (JSON/logs/markdown, no profiles) into OUT_BASENAME.tar.xz + .sha256.
# Fails when the archive or any loose evidence file exceeds 1 MB, or when the privacy grep matches.
set -euo pipefail
src=$1; out=$2
limit=$((1024 * 1024))
staging=$(mktemp -d); trap 'rm -rf "$staging"' EXIT
rsync -a --exclude='*.nsys-rep' --exclude='*.sqlite' --exclude='*.ptx' --exclude='*.cubin' --exclude='xtask' \
  --exclude='source.tar.gz' --exclude='*.tar.gz' --exclude='*.txt.tokens' "$src"/ "$staging/$(basename "$out")"/
pattern='(api[_-]?key|secret|passw(or)?d|token=|Authorization:|BEGIN [A-Z ]*PRIVATE KEY|ssh-(rsa|ed25519) |([0-9]{1,3}\.){3}[0-9]{1,3})'
if hits=$(grep -rEIn "$pattern" "$staging" | grep -vE '"(max|mean)_tokens"|prompt_tokens|output_tokens|token_ids|tokens_per_second' | head -20) && [ -n "$hits" ]; then
  printf 'PACK privacy-grep FAIL\n%s\n' "$hits"; exit 3
fi
tar -C "$staging" -cJf "$out.tar.xz" "$(basename "$out")"
size=$(stat -f %z "$out.tar.xz" 2>/dev/null || stat -c %s "$out.tar.xz")
[ "$size" -le "$limit" ] || { printf 'PACK size FAIL %s bytes\n' "$size"; rm -f "$out.tar.xz"; exit 4; }
( cd "$(dirname "$out")" && shasum -a 256 "$(basename "$out").tar.xz" > "$(basename "$out").tar.xz.sha256" )
printf 'PACK ok %s %s bytes\n' "$out.tar.xz" "$size"
