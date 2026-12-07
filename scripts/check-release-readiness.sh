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
    "Host import check and report: on Linux only stubbed tools have run."
    "Docker images and npm: the mesh-packaging handoff is off. Its new contract is only a draft that mesh-packaging has not adopted, and the dispatch is not wired."
    "GPU smoke: a MeshLLM host has not yet downloaded and loaded the pinned Skippy release's ROCm runtime on a representative AMD machine. CUDA is done on NVIDIA."
    "Updating from 0.80.0 on Windows: the step that swaps in the new runtime and manifest is a PowerShell script that no automated test runs; it has run by hand. The Unix path is covered."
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
