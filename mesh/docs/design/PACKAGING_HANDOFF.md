# Packaging handoff (draft)

The MeshLLM producer writes the inventory and can send the request from a
stable release. Keep `MESH_PACKAGING_DISPATCH` off until the receiver passes
the two-repository dry run.

## Why the old contract no longer fits

Until 0.80.0 a MeshLLM release carried one product archive per backend and its
own `native-runtimes.json`. mesh-packaging mirrored those archives into Docker
images, Homebrew and npm. The dispatch named the release by tag, tag commit
and the SHA-256 of that `native-runtimes.json`, and mesh-packaging answered
with a receipt holding the same three values.

A release now carries one host product per platform. The GPU runtimes and
their catalog belong to the Skippy release that MeshLLM pins. One digest can
no longer name everything a package is built from, so the contract names both
releases.

## What MeshLLM hands over

MeshLLM does not build GPU products. mesh-packaging composes each of its
products from the one host archive for the platform and a runtime it has
verified against the Skippy catalog.

The dispatch (`repository_dispatch`, type `mesh-llm-release`) carries:

| Field | Meaning |
|---|---|
| `ref`, `version` | The release tag and version. The receiver defaults to the fixed upstream repository, `Mesh-LLM/mesh-llm`. |
| `expected_mesh_sha` | The commit the tag points at. |
| `expected_mesh_assets_sha256` | SHA-256 of the bytes of the release asset `release-assets.sha256`, defined below. |
| `skippy.repository`, `skippy.release` | The Skippy release this MeshLLM was built against. |
| `skippy.expected_catalog_sha256` | SHA-256 of that release's `native-runtimes.json`. |
| `correlation_id` | `mesh-<run id>-<attempt>`, which becomes the packaging run's title. |
| `dry_run`, `publish_images`, `publish_release_assets`, `publish_npm` | As before. |

`expected_manifest_sha256` is retired, not reused. It meant "MeshLLM's
catalog", and giving the same name a new meaning would let an old consumer
accept a digest of the wrong file.

### The asset inventory

`release-assets.sha256` is the inventory of the assets MeshLLM itself produced
for the release, written once, just before the dispatch. It is not a listing
of whatever the release holds later.

- **Contents.** One line per MeshLLM-produced asset: the lowercase SHA-256 of
  the asset, two spaces, the asset name, then a line feed. No other lines, no
  carriage returns, no trailing blank line. UTF-8, though every name is ASCII.
- **Not listed.** The inventory itself, and any checksum or signature of it.
  Listing them would make the definition circular.
- **Order.** Lines are sorted by asset name, compared byte by byte.
- **Names.** Each name matches `^[A-Za-z0-9][A-Za-z0-9._+-]*$`, so it has no
  path separator and no leading dot. A name may appear once. A consumer
  rejects an inventory that breaks any of these rules instead of repairing it.
- **Fixed at handoff.** MeshLLM never rewrites it. Assets that mesh-packaging
  or anyone else uploads to the release afterwards are not in it and do not
  change it. A consumer checks the assets it uses against their lines, and
  ignores release assets that have no line.

The digest of this file is bound together with the tag commit and the Skippy
catalog digest. None of the three stands in for another.

The release publish job writes this inventory after all MeshLLM assets have
been staged and verified. It uploads the inventory alongside those assets.

### Rehearse with a published release

For a published release that predates the inventory, run **Prepare a
packaging inventory fixture** from MeshLLM `main`. Supply the release tag and
its full tag commit SHA. The workflow checks the tag, snapshots the published
asset digests, and resolves the Skippy release and runtime catalog from the
tagged MeshLLM pin. The resulting Actions artifact contains only
`release-assets.sha256`. The release remains untouched.

Supply the run summary's inputs to the manual mesh-packaging workflow.
Enable validation for native packages and images, Homebrew, and npm.
Keep dry run enabled and all publication inputs disabled. The receiver needs
Actions read access to fetch the MeshLLM fixture by artifact ID. If its token
lacks access, download the fixture as an authorized maintainer and supply its
base64-encoded bytes in `mesh_inventory_fixture_base64` with the same
inventory digest. Leave the artifact ID empty in that case. For a newer
release with its own inventory, use its published inventory and digest
directly.

To test the live handoff with a published prerelease, enable
`dispatch_rehearsal` in **Prepare a packaging inventory fixture**. The
workflow sends the fixture through the same repository dispatch and secret
as a stable release. The fixture replaces the `version` field in the payload
and mesh-packaging derives the version from the tag. The receiver requires
dry run and all three publication flags off, then validates native packages
and images, Homebrew, and npm.

Find the downstream run by the correlation ID in the MeshLLM run summary.
Check that its successful receipt matches the published tag commit and both
digests, with all publication flags false and publish jobs skipped.

## What mesh-packaging must check

- The tag resolves to `expected_mesh_sha`.
- `release-assets.sha256` has the expected digest and follows the rules above,
  and every MeshLLM asset it downloads has a line and matches it.
- The Skippy catalog it downloads has the expected digest, and every runtime
  it packages matches its catalog entry.
- Each host archive holds `host-imports.json` whose `binary_sha256` is the
  SHA-256 of the host in that archive.

## The receipt

Schema `mesh-packaging-readiness-v2`, uploaded as the artifact
`packaging-readiness` holding only `packaging-readiness.json`:

```json
{
  "schema": "mesh-packaging-readiness-v2",
  "status": "success",
  "correlation_id": "mesh-123-1",
  "packaging_run_id": 456,
  "packaging_run_attempt": 1,
  "upstream": {"repository": "Mesh-LLM/mesh-llm", "ref": "v1.2.3", "sha": "<40 hex>", "assets_sha256": "<64 hex>"},
  "skippy": {"repository": "Mesh-LLM/skippy", "release": "v1.2.3", "catalog_sha256": "<64 hex>"},
  "requested": {"publish_images": "true", "publish_release_assets": "true", "publish_npm": "true"},
  "results": {"plan": "success", "...": "success"}
}
```

`upstream` and `skippy` are the values mesh-packaging verified, not an echo of
the dispatch.

## How MeshLLM waits

`scripts/wait-packaging-receipt.sh` does what the removed
`release packaging-receipt` tool did, with the digest check split in two:

- It finds the one `repository_dispatch` run of `images-release.yml` titled
  `Packaging · <correlation_id>` created since the release run started. Two
  such runs is an error.
- A run that concludes anything but `success`, or reports an unknown status,
  is an error. So is any failed GitHub request.
- It reads the receipt of the current attempt and requires every field above
  to match, all three publications to have been requested, and every result
  to be `success`. A `v1` receipt is refused.
- The receipt archive must hold one regular file of at most 1 MiB unpacked.
  An expired `packaging-readiness` artifact on the run, even from an earlier
  attempt, is an error. That is deliberately conservative: the run is refused
  instead of guessing which receipts still count.
- Each GitHub request gets at most a minute, or what is left of the wait, and
  at most 1 MiB of response and 4 KiB of error text. A stalled, failed or
  oversized request is an error. A stalled request is asked to stop and then
  killed a second later, with everything it started.
- It re-reads the run afterwards and fails if it was re-run meanwhile.
- It gives up after two hours.

`scripts/tests/wait-packaging-receipt-test.sh` covers these with a stub `gh`.
`scripts/tests/packaging-handoff-test.sh` covers the inventory, rehearsal
fixture, and production dispatch payload using stubbed GitHub responses.
