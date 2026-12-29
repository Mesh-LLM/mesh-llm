#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
expect_failure() {
    if "$@" >"$tmp/unexpected.stdout" 2>"$tmp/failure"; then
        printf 'unexpected success: %s\n' "$*" >&2
        exit 1
    fi
}

mkdir "$tmp/assets"
printf z >"$tmp/assets/z.tar.gz"
printf a >"$tmp/assets/A.sha256"
printf x >"$tmp/assets/a.zip"
"$scripts/write-release-asset-inventory.sh" "$tmp/assets"
(
    cd "$tmp/assets"
    sha256sum A.sha256 a.zip z.tar.gz
) >"$tmp/expected"
cmp "$tmp/expected" "$tmp/assets/release-assets.sha256"
expect_failure "$scripts/write-release-asset-inventory.sh" "$tmp/assets"
cmp "$tmp/expected" "$tmp/assets/release-assets.sha256"
mkdir "$tmp/unsafe"
expect_failure "$scripts/write-release-asset-inventory.sh" "$tmp/unsafe"
touch "$tmp/unsafe/bad name"
expect_failure "$scripts/write-release-asset-inventory.sh" "$tmp/unsafe"
rm "$tmp/unsafe/bad name"
ln -s "$tmp/assets/a.zip" "$tmp/unsafe/asset.zip"
expect_failure "$scripts/write-release-asset-inventory.sh" "$tmp/unsafe"
test ! -e "$tmp/unsafe/release-assets.sha256"

mkdir "$tmp/bin"
export GITHUB_OUTPUT="$tmp/results"
export FIXTURE_DIR="$tmp"
export MESH_SHA=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
export SKIPPY_SHA=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
{
    echo 'pin_url="https://github.com/Mesh-LLM/skippy"'
    printf 'pin_rev="%s"\n' "$SKIPPY_SHA"
    echo 'pin_version="0.80.11"'
} >"$tmp/pin.sh"
printf '%s\n' '{"schema_version":2,"release_version":"0.80.11","artifacts":[{"id":"linux-cpu","skippy_abi":"0.2.1","platform":{"os":"linux","arch":"x86_64"},"backend":{"kind":"cpu"},"url":"https://example.invalid/cpu.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}' >"$tmp/native-runtimes.json"
(cd "$tmp" && sha256sum native-runtimes.json >native-runtimes.json.sha256)
catalog_sha="$(cut -d ' ' -f 1 "$tmp/native-runtimes.json.sha256")"

cat >"$tmp/bin/git" <<'STUB'
#!/usr/bin/env bash
set -eu
[[ "$1" == ls-remote ]]
case "$2" in
    https://github.com/Mesh-LLM/mesh-llm)
        printf '%s\t%s\n' "$MESH_SHA" 'refs/tags/v0.81.0-rc.2^{}' ;;
    https://github.com/Mesh-LLM/skippy)
        printf '%s\t%s\n' "$SKIPPY_SHA" 'refs/tags/v0.80.11' ;;
    *) exit 1 ;;
esac
STUB
cat >"$tmp/bin/curl" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
out=""
while (($# > 1)); do
    if [[ "$1" == --output ]]; then out="$2"; shift; fi
    shift
done
case "$1" in
    https://github.com/Mesh-LLM/skippy/releases/download/v0.80.11/native-runtimes.json*)
        cp "$FIXTURE_DIR/${1##*/}" "$out" ;;
    *) exit 1 ;;
esac
STUB
cat >"$tmp/bin/gh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
case "$*" in
    "api repos/Mesh-LLM/mesh-llm/releases/tags/v0.81.0-rc.2")
        echo '{"id":123,"tag_name":"v0.81.0-rc.2","draft":false,"published_at":"2026-12-05T00:00:00Z"}' ;;
    "api --paginate --slurp repos/Mesh-LLM/mesh-llm/releases/123/assets?per_page=100")
        cat "$FIXTURE_DIR/assets.json" ;;
    "api -H Accept: application/vnd.github.raw+json repos/Mesh-LLM/mesh-llm/contents/scripts/skippy-pin.sh?ref=$MESH_SHA")
        cat "$FIXTURE_DIR/pin.sh" ;;
    "api repos/Mesh-LLM/mesh-packaging/actions/workflows/images-release.yml/runs?per_page=1")
        exit 0 ;;
    "api --method POST repos/Mesh-LLM/mesh-packaging/dispatches --input -")
        jq -e 'select((.client_payload | length) <= 10)' >"$FIXTURE_DIR/dispatch.json" ;;
    *) exit 1 ;;
esac
STUB
chmod +x "$tmp/bin/"*
export PATH="$tmp/bin:$PATH"

[[ "$("$scripts/identify-packaging-skippy-release.sh" "$tmp/pin.sh")" == "v0.80.11 $catalog_sha" ]]
cp "$tmp/native-runtimes.json.sha256" "$tmp/catalog.good"
printf 'wrong checksum\n' >"$tmp/native-runtimes.json.sha256"
expect_failure "$scripts/identify-packaging-skippy-release.sh" "$tmp/pin.sh"
mv "$tmp/catalog.good" "$tmp/native-runtimes.json.sha256"
printf 'pin_rev="cccccccccccccccccccccccccccccccccccccccc"\n' >>"$tmp/pin.sh"
expect_failure "$scripts/identify-packaging-skippy-release.sh" "$tmp/pin.sh"
sed '$d' "$tmp/pin.sh" >"$tmp/pin.good"
mv "$tmp/pin.good" "$tmp/pin.sh"

cat >"$tmp/assets.json" <<'JSON'
[[{"name":"z.tar.gz","state":"uploaded","digest":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}],
 [{"name":"A.sha256","state":"uploaded","digest":"sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}]]
JSON
"$scripts/prepare-packaging-inventory-fixture.sh" v0.81.0-rc.2 "$MESH_SHA" "$tmp/fixture"
cat >"$tmp/fixture.expected" <<'TEXT'
bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb  A.sha256
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  z.tar.gz
TEXT
cmp "$tmp/fixture.expected" "$tmp/fixture/release-assets.sha256"
digest="$(sha256sum <"$tmp/fixture.expected")"
digest="${digest%% *}"
grep -qxF "expected_mesh_assets_sha256=$digest" "$GITHUB_OUTPUT"
grep -qxF "expected_skippy_catalog_sha256=$catalog_sha" "$GITHUB_OUTPUT"
expect_failure "$scripts/prepare-packaging-inventory-fixture.sh" v0.81.0-rc.2 "$SKIPPY_SHA" "$tmp/bad-fixture"
jq '.[0][0].name = "A.sha256"' "$tmp/assets.json" >"$tmp/duplicate.json"
mv "$tmp/duplicate.json" "$tmp/assets.json"
expect_failure "$scripts/prepare-packaging-inventory-fixture.sh" v0.81.0-rc.2 "$MESH_SHA" "$tmp/bad-fixture"
test ! -e "$tmp/bad-fixture"
test ! -e "$tmp/dispatch.json"

export GITHUB_REPOSITORY=Mesh-LLM/mesh-llm GITHUB_RUN_ID=123 GITHUB_RUN_ATTEMPT=2 GH_TOKEN=fixture-token
expect_failure "$scripts/dispatch-packaging-release.sh" v0.81.0-rc.2 "$MESH_SHA" "$digest" v0.80.11 "$catalog_sha"
test ! -e "$tmp/dispatch.json"
"$scripts/dispatch-packaging-release.sh" v0.81.0 "$MESH_SHA" "$digest" v0.80.11 "$catalog_sha"
grep -qxF correlation_id=mesh-123-2 "$GITHUB_OUTPUT"
jq -e --arg commit "$MESH_SHA" --arg digest "$digest" --arg catalog "$catalog_sha" '
    . == {event_type: "mesh-llm-release", client_payload: {
        ref: "v0.81.0", version: "0.81.0",
        expected_mesh_sha: $commit, expected_mesh_assets_sha256: $digest,
        skippy: {repository: "Mesh-LLM/skippy", release: "v0.80.11", expected_catalog_sha256: $catalog},
        correlation_id: "mesh-123-2", dry_run: false, publish_images: true,
        publish_release_assets: true, publish_npm: true
    }}' "$tmp/dispatch.json" >/dev/null

rm "$tmp/dispatch.json"
rehearsal=(--rehearsal-inventory "$tmp/fixture/release-assets.sha256")
expect_failure env GITHUB_REF=refs/heads/test "$scripts/dispatch-packaging-release.sh" "${rehearsal[@]}" v0.81.0-rc.2 "$MESH_SHA" "$digest" v0.80.11 "$catalog_sha"
export GITHUB_REF=refs/heads/main
expect_failure "$scripts/dispatch-packaging-release.sh" "${rehearsal[@]}" v0.81.0 "$MESH_SHA" "$digest" v0.80.11 "$catalog_sha"
expect_failure "$scripts/dispatch-packaging-release.sh" "${rehearsal[@]}" v0.81.0-rc.2 "$MESH_SHA" "$catalog_sha" v0.80.11 "$catalog_sha"
test ! -e "$tmp/dispatch.json"
"$scripts/dispatch-packaging-release.sh" "${rehearsal[@]}" v0.81.0-rc.2 "$MESH_SHA" "$digest" v0.80.11 "$catalog_sha"
jq -e --arg commit "$MESH_SHA" --arg digest "$digest" --arg catalog "$catalog_sha" --rawfile fixture "$tmp/fixture.expected" '
    . == {event_type: "mesh-llm-release", client_payload: {
        ref: "v0.81.0-rc.2", mesh_inventory_fixture_base64: ($fixture | @base64),
        expected_mesh_sha: $commit, expected_mesh_assets_sha256: $digest,
        skippy: {repository: "Mesh-LLM/skippy", release: "v0.80.11", expected_catalog_sha256: $catalog},
        correlation_id: "mesh-123-2", dry_run: true, publish_images: false,
        publish_release_assets: false, publish_npm: false
    }}' "$tmp/dispatch.json" >/dev/null
