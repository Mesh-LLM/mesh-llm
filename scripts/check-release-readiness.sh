#!/usr/bin/env bash

set -euo pipefail

version="${1#v}"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
    echo "Invalid release version: $1" >&2
    exit 1
fi

prerelease=false
[[ "$version" != *-* ]] || prerelease=true

{
    echo "tag=v$version"
    echo "version=$version"
    echo "prerelease=$prerelease"
} >> "$GITHUB_OUTPUT"
