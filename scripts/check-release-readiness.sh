#!/usr/bin/env bash

set -euo pipefail

version="${1#v}"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
    echo "Invalid release version: $1" >&2
    exit 1
fi

prerelease=false
[[ "$version" != *-* ]] || prerelease=true

severity=error
[[ "$2" != true && "$prerelease" != true ]] || severity=warning
if ! "$(dirname "$0")/identify-packaging-skippy-release.sh" >/dev/null; then
    echo "::$severity::Not release-ready: no published Skippy release with a runtime catalog was found for the pinned commit (reason above), so hosts would have no GPU runtime to download. Pin a published Skippy release."
    [[ "$severity" == warning ]] || exit 1
fi

{
    echo "tag=v$version"
    echo "version=$version"
    echo "prerelease=$prerelease"
} >> "$GITHUB_OUTPUT"
