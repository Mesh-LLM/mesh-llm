#!/usr/bin/env bash
# Print <Skippy tag> <catalog SHA-256> from the Mesh source's exact release pin.
set -euo pipefail

(($# <= 1)) || { echo "usage: $0 [tagged-skippy-pin-script]" >&2; exit 2; }
repo_url=https://github.com/Mesh-LLM/skippy
if (($#)); then
    # The rehearsal reads committed pin values without executing code from an
    # older tag. The live release uses the normal workspace pin validation.
    url="$(sed -n 's/^pin_url="\([^"]*\)"$/\1/p' "$1")"
    commit="$(sed -n 's/^pin_rev="\([^"]*\)"$/\1/p' "$1")"
    version="$(sed -n 's/^pin_version="\([^"]*\)"$/\1/p' "$1")"
else
    pin="$("$(dirname "$0")/skippy-pin.sh")"
    read -r url commit version <<<"$pin"
fi
if [[ "${url%.git}" != "$repo_url" || ! "$commit" =~ ^[0-9a-f]{40}$ ||
      ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "the Mesh source must pin an exact published Skippy release" >&2
    exit 1
fi
tag="v$version"
resolved="$(git ls-remote "$repo_url" "refs/tags/$tag" "refs/tags/$tag^{}" |
    LC_ALL=C sort -k2 | tail -n 1 | cut -f1)"
[[ "$resolved" == "$commit" ]] || { echo "Skippy $tag does not resolve to the Mesh pin" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
base="$repo_url/releases/download/$tag"
for name in native-runtimes.json native-runtimes.json.sha256; do
    curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 3 --max-time 60 --max-filesize 1048576 --output "$work/$name" "$base/$name"
done
digest="$(sha256sum <"$work/native-runtimes.json")"
digest="${digest%% *}"
if [[ "$(cat "$work/native-runtimes.json.sha256")" != "$digest  native-runtimes.json" ]]; then
    echo "the Skippy runtime catalog does not match its published checksum" >&2
    exit 1
fi
jq -e --arg version "$version" '.schema_version == 2 and .release_version == $version and
    (.artifacts | arrays | length > 0)' "$work/native-runtimes.json" >/dev/null ||
    { echo "unexpected runtime catalog for Skippy $tag" >&2; exit 1; }
printf '%s %s\n' "$tag" "$digest"
