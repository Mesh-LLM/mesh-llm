#!/usr/bin/env bash

set -euo pipefail

version="${1#v}"
canary="$2"
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
    echo "Invalid release version: $1" >&2
    exit 1
fi

prerelease=false
[[ "$version" != *-* ]] || prerelease=true

missing=(
    "Docker images and npm: the mesh-packaging handoff needs a successful two-repository rehearsal before stable packaging can be enabled."
    "GPU smoke: a MeshLLM host has not yet downloaded and loaded the pinned Skippy release's ROCm runtime on a representative AMD machine. CUDA is done on NVIDIA."
)

severity=error
if [[ "$canary" == "true" || "$prerelease" == "true" ]]; then
    severity=warning
fi
for item in "${missing[@]}"; do
    echo "::$severity::Not release-ready: $item"
done
if [[ "$severity" == "error" && ${#missing[@]} -gt 0 ]]; then
    exit 1
fi

{
    echo "tag=v$version"
    echo "version=$version"
    echo "prerelease=$prerelease"
} >> "$GITHUB_OUTPUT"
