#!/usr/bin/env bash
# Write the immutable inventory of the MeshLLM-produced release assets.
set -euo pipefail
export LC_ALL=C

(($# == 1)) || { echo "usage: $0 <release-artifact-dir>" >&2; exit 2; }
cd "$1"

inventory=release-assets.sha256
shopt -s dotglob nullglob
assets=(*)
((${#assets[@]})) || { echo "release asset directory is empty" >&2; exit 1; }
for asset in "${assets[@]}"; do
    if [[ ! "$asset" =~ ^[A-Za-z0-9][A-Za-z0-9._+-]*$ ||
          "$asset" == "$inventory" || "$asset" == "$inventory".* ||
          ! -f "$asset" || -L "$asset" ]]; then
        printf 'invalid release asset: %q\n' "$asset" >&2
        exit 1
    fi
done

tmp="$(mktemp .release-assets.XXXXXXXX)"
trap 'rm -f "$tmp"' EXIT
# Globbing under the C locale orders the names byte by byte.
for asset in "${assets[@]}"; do
    hash="$(sha256sum <"$asset")"
    printf '%s  %s\n' "${hash%% *}" "$asset"
done >"$tmp"
chmod 0644 "$tmp"
# Link atomically and refuse to replace an inventory if another writer won.
ln "$tmp" "$inventory"
[[ -f "$inventory" && ! -L "$inventory" ]]
