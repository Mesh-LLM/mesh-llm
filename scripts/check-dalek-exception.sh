#!/usr/bin/env bash
# deny.toml ignores RUSTSEC-2026-0620 by advisory ID, which covers every
# curve25519-dalek version. Only 4.1.3 is safe to exempt (stable builds never
# select the affected backend), so refuse any other resolved version below 5.1.0.
set -euo pipefail

lockfile="${1:-Cargo.lock}"
versions="$(awk '/^name = "curve25519-dalek"$/ { getline; gsub(/version = |"/, ""); print }' "$lockfile")"
status=0
while read -r version; do
    [[ -z "$version" || "$version" == 4.1.3 ]] && continue
    if [[ "$(printf '5.1.0\n%s\n' "$version" | sort -V | head -n1)" != 5.1.0 ]]; then
        echo "curve25519-dalek $version is below 5.1.0 (RUSTSEC-2026-0620); deny.toml exempts only 4.1.3" >&2
        status=1
    fi
done <<<"$versions"
exit "$status"
