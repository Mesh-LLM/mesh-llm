#!/usr/bin/env bash
# Snapshot a published release's GitHub-verified digests for a packaging dry run.
# This fixture lives in an Actions artifact and never modifies the release.
set -euo pipefail

(($# == 3)) || { echo "usage: $0 <tag> <tag-commit> <output-dir>" >&2; exit 2; }
tag="$1" commit="$2" output="$3"
mesh=Mesh-LLM/mesh-llm
if [[ ! "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ||
      ! "$commit" =~ ^[0-9a-f]{40}$ ]]; then
    echo "expected a MeshLLM release tag and its full commit SHA" >&2
    exit 1
fi
resolved="$(git ls-remote "https://github.com/$mesh" "refs/tags/$tag" "refs/tags/$tag^{}" |
    LC_ALL=C sort -k2 | tail -n 1 | cut -f1)"
[[ "$resolved" == "$commit" ]] || { echo "$tag does not resolve to the expected Mesh commit" >&2; exit 1; }

release="$(gh api "repos/$mesh/releases/tags/$tag")"
release_id="$(jq -er --arg tag "$tag" 'select(.tag_name == $tag and .draft == false and
    (.published_at | type == "string" and length > 0)) | .id | numbers' <<<"$release")"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# Only releases without an official inventory need this fixture. For later
# releases, use the inventory the publisher already attached to the release.
gh api --paginate --slurp "repos/$mesh/releases/$release_id/assets?per_page=100" |
    jq -er '[.[][]] | sort_by(.name) |
        if length == 0 or ([.[].name] | length != (unique | length)) or
            any(.[]; .state != "uploaded" or
                (.name | test("^[A-Za-z0-9][A-Za-z0-9._+-]*$") | not) or
                (.name | contains("\n")) or (.name | contains("\r")) or
                (.name | test("^release-assets\\.sha256($|\\.)")) or
                ((.digest // "") | test("^sha256:[a-f0-9]{64}$") | not))
        then error("expected unique published assets with SHA-256 digests and no official inventory")
        else .[] | "\(.digest | ltrimstr("sha256:"))  \(.name)" end' >"$work/release-assets.sha256"

gh api -H 'Accept: application/vnd.github.raw+json' \
    "repos/$mesh/contents/scripts/skippy-pin.sh?ref=$commit" >"$work/skippy-pin.sh"
skippy="$("$(dirname "$0")/identify-packaging-skippy-release.sh" "$work/skippy-pin.sh")"
read -r skippy_tag skippy_catalog <<<"$skippy"
digest="$(sha256sum <"$work/release-assets.sha256")"
mkdir "$output"
cp "$work/release-assets.sha256" "$output/"
{
    printf 'mesh_ref=%s\n' "$tag"
    printf 'expected_mesh_sha=%s\n' "$commit"
    printf 'expected_mesh_assets_sha256=%s\n' "${digest%% *}"
    printf 'skippy_release=%s\n' "$skippy_tag"
    printf 'expected_skippy_catalog_sha256=%s\n' "$skippy_catalog"
} >>"$GITHUB_OUTPUT"
