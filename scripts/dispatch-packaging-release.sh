#!/usr/bin/env bash
# Dispatch packaging for a published Mesh release bound to both exact inventories.
set -euo pipefail

(($# != 0)) || { echo "missing release identity for packaging dispatch" >&2; exit 2; }
fixture_path=
if [[ "$1" == --rehearsal-inventory && $# == 7 ]]; then
    fixture_path="$2"
    [[ -n "$fixture_path" ]] || { echo "missing rehearsal inventory path" >&2; exit 2; }
    shift 2
fi
(($# == 5)) || { echo "usage: $0 <tag> <commit> <asset-sha> <skippy-tag> <skippy-catalog-sha>" >&2; exit 2; }
tag="$1" commit="$2" assets="$3" skippy="$4" catalog="$5"
mesh=Mesh-LLM/mesh-llm
packaging=Mesh-LLM/mesh-packaging
tag_pattern='^v[0-9]+\.[0-9]+\.[0-9]+$'
if [[ -n "$fixture_path" ]]; then
    tag_pattern='^v[0-9]+\.[0-9]+\.[0-9]+-[0-9A-Za-z.-]+$'
fi
if [[ "${GITHUB_REPOSITORY:-}" != "$mesh" || ! "${GITHUB_RUN_ID:-}" =~ ^[1-9][0-9]*$ ||
      ! "${GITHUB_RUN_ATTEMPT:-}" =~ ^[1-9][0-9]*$ || ! "$tag" =~ $tag_pattern ||
      ! "$skippy" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ || ! "$commit" =~ ^[0-9a-f]{40}$ ||
      ! "$assets" =~ ^[0-9a-f]{64}$ || ! "$catalog" =~ ^[0-9a-f]{64}$ ]]; then
    echo "invalid Mesh or Skippy release identity for packaging dispatch" >&2
    exit 1
fi
fixture=
if [[ -n "$fixture_path" ]]; then
    [[ "${GITHUB_REF:-}" == refs/heads/main && -f "$fixture_path" && -s "$fixture_path" ]] || {
        echo "dispatch rehearsals require a nonempty inventory fixture and MeshLLM main" >&2
        exit 1
    }
    [[ "$(wc -c <"$fixture_path")" -le 32768 ]] || { echo "rehearsal inventory exceeds 32 KiB" >&2; exit 1; }
    digest="$(sha256sum <"$fixture_path")"
    [[ "${digest%% *}" == "$assets" ]] || { echo "rehearsal inventory digest does not match" >&2; exit 1; }
    fixture="$(base64 <"$fixture_path" | tr -d '\n')"
fi
[[ -n "${GH_TOKEN:-}" ]] || {
    echo "MESH_AGENT_IMAGES_DISPATCH_TOKEN must grant Contents write and Actions read on $packaging" >&2
    exit 1
}
gh api "repos/$packaging/actions/workflows/images-release.yml/runs?per_page=1" >/dev/null

correlation="mesh-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
jq -n --arg ref "$tag" --arg version "${tag#v}" \
    --arg mesh_sha "$commit" --arg assets "$assets" --arg skippy "$skippy" \
    --arg catalog "$catalog" --arg correlation "$correlation" --arg fixture "$fixture" '{
        event_type: "mesh-llm-release",
        client_payload: ({
            ref: $ref,
            expected_mesh_sha: $mesh_sha, expected_mesh_assets_sha256: $assets,
            skippy: {repository: "Mesh-LLM/skippy", release: $skippy, expected_catalog_sha256: $catalog},
            correlation_id: $correlation, dry_run: ($fixture != ""), publish_images: ($fixture == ""),
            publish_release_assets: ($fixture == ""), publish_npm: ($fixture == "")
        } + (if $fixture == "" then {version: $version} else {mesh_inventory_fixture_base64: $fixture} end))
    }' | gh api --method POST "repos/$packaging/dispatches" --input -
printf 'correlation_id=%s\n' "$correlation" >>"$GITHUB_OUTPUT"
