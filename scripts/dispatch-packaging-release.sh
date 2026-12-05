#!/usr/bin/env bash
# Dispatch the stable, published Mesh release bound to both exact inventories.
set -euo pipefail

(($# == 5)) || { echo "usage: $0 <tag> <commit> <asset-sha> <skippy-tag> <skippy-catalog-sha>" >&2; exit 2; }
tag="$1" commit="$2" assets="$3" skippy="$4" catalog="$5"
mesh=Mesh-LLM/mesh-llm
packaging=Mesh-LLM/mesh-packaging
if [[ "${GITHUB_REPOSITORY:-}" != "$mesh" || ! "${GITHUB_RUN_ID:-}" =~ ^[1-9][0-9]*$ ||
      ! "${GITHUB_RUN_ATTEMPT:-}" =~ ^[1-9][0-9]*$ || ! "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ||
      ! "$skippy" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ || ! "$commit" =~ ^[0-9a-f]{40}$ ||
      ! "$assets" =~ ^[0-9a-f]{64}$ || ! "$catalog" =~ ^[0-9a-f]{64}$ ]]; then
    echo "invalid Mesh or Skippy release identity for packaging dispatch" >&2
    exit 1
fi
[[ -n "${GH_TOKEN:-}" ]] || {
    echo "MESH_AGENT_IMAGES_DISPATCH_TOKEN must grant Contents write and Actions read on $packaging" >&2
    exit 1
}
gh api "repos/$packaging/actions/workflows/images-release.yml/runs?per_page=1" >/dev/null

correlation="mesh-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
jq -n --arg repository "$mesh" --arg ref "$tag" --arg version "${tag#v}" \
    --arg mesh_sha "$commit" --arg assets "$assets" --arg skippy "$skippy" \
    --arg catalog "$catalog" --arg correlation "$correlation" '{
        event_type: "mesh-llm-release",
        client_payload: {
            repository: $repository, ref: $ref, version: $version,
            expected_mesh_sha: $mesh_sha, expected_mesh_assets_sha256: $assets,
            skippy: {repository: "Mesh-LLM/skippy", release: $skippy, expected_catalog_sha256: $catalog},
            correlation_id: $correlation, dry_run: false, publish_images: true,
            publish_release_assets: true, publish_npm: true
        }
    }' | gh api --method POST "repos/$packaging/dispatches" --input -
printf 'correlation_id=%s\n' "$correlation" >>"$GITHUB_OUTPUT"
