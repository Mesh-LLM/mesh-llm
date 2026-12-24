#!/usr/bin/env bash
# Print <Skippy tag> <catalog SHA-256> from the Mesh source's exact release pin.
# Exit 1 means the pin is not a usable Skippy release. Exit 3 means GitHub could
# not be asked, which says nothing about the pin.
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
    LC_ALL=C sort -k2 | tail -n 1 | cut -f1)" || exit 3
[[ "$resolved" == "$commit" ]] || { echo "Skippy $tag does not resolve to the Mesh pin" >&2; exit 1; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
base="$repo_url/releases/download/$tag"
for name in native-runtimes.json native-runtimes.json.sha256; do
    status="$(curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' \
        --retry 3 --max-time 60 --max-filesize 1048576 --write-out '%{http_code}' \
        --output "$work/$name" "$base/$name")" || {
        [[ "$status" == 404 ]] || exit 3
        echo "Skippy $tag has no $name" >&2
        exit 1
    }
done
digest="$(sha256sum <"$work/native-runtimes.json")"
digest="${digest%% *}"
if [[ "$(cat "$work/native-runtimes.json.sha256")" != "$digest  native-runtimes.json" ]]; then
    echo "the Skippy runtime catalog does not match its published checksum" >&2
    exit 1
fi
# Each entry needs what a host uses to pick a runtime and download it: a host
# refuses the whole catalog when one entry is unreadable.
jq -e --arg version "$version" '.schema_version == 2 and .release_version == $version and
    (.artifacts | arrays | length > 0 and all(
        ([.id, .skippy_abi, .platform.os, .platform.arch, .backend.kind, .url, .sha256] |
            all(type == "string" and length > 0)) and
        (.sha256 | test("^(sha256:)?[0-9A-Fa-f]{64}$"))))' "$work/native-runtimes.json" >/dev/null ||
    { echo "unexpected runtime catalog for Skippy $tag" >&2; exit 1; }
printf '%s %s\n' "$tag" "$digest"
