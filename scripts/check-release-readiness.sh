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
status=0
"$(dirname "$0")/identify-packaging-skippy-release.sh" >/dev/null || status=$?
if ((status == 3)); then
    echo "::$severity::Not release-ready: GitHub could not be asked about the pinned Skippy release (reason above). Rerun this job."
elif ((status != 0)); then
    echo "::$severity::Not release-ready: no published Skippy release with a usable runtime catalog was found for the pinned commit (reason above), so hosts would have no GPU runtime to download. Pin a published Skippy release."
fi
((status == 0)) || [[ "$severity" == warning ]] || exit 1

{
    echo "tag=v$version"
    echo "version=$version"
    echo "prerelease=$prerelease"
} >> "$GITHUB_OUTPUT"
