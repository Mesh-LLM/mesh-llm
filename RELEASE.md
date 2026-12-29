# Releasing mesh-llm

A release is one MeshLLM host per platform, plus the Swift, Kotlin and Node
SDK artifacts. Each archive carries the default Skippy runtime for its platform,
built from source at the Skippy commit this source pins, and the host downloads
a GPU runtime from Skippy when a machine needs one.

Install plugin binaries from [catalog plugin sets](mesh/docs/plugins/README.md).
Setup and update can offer the `recommended` set. Catalog installs verify the
entry's pinned version and per-platform SHA-256. Direct GitHub installs verify
the digest GitHub reports. A local `--archive` install has no catalog pin.

| Platform | Archive | Bundled runtime |
|---|---|---|
| macOS arm64 | `mesh-llm-aarch64-apple-darwin.tar.gz` | Metal |
| Linux x86_64 | `mesh-llm-x86_64-unknown-linux-gnu.tar.gz` | CPU |
| Linux arm64 | `mesh-llm-aarch64-unknown-linux-gnu.tar.gz` | CPU |
| Windows x86_64 | `mesh-llm-x86_64-pc-windows-msvc.zip` | CPU |
| Windows ARM64 | `mesh-llm-aarch64-pc-windows-msvc.zip` | CPU |

Every archive is also published under a versioned name
(`mesh-llm-<tag>-<target>`), and each has a `.sha256` file.

## Stable release readiness

`release.yml` validates the requested version in its first job, `release_readiness`.

- **A published Skippy release.** The host downloads GPU runtimes from the
  Skippy release named by its pinned package version. Before a release, pin a
  commit that a Skippy release tag points at. That commit is not on Skippy's
  `main`, so `cargo update` alone cannot select it: on every Skippy line of the
  root `Cargo.toml`, replace `branch = "main"` with `rev = "<tagged commit>"`,
  then run `cargo update -p skippy-ffi`. The job stops a stable release when the
  pinned commit is not the tagged one or that release has no
  `native-runtimes.json` a host can download from. Prereleases and canaries only
  get a warning. If GitHub could not be reached, the job says so: rerun it.
  Run `scripts/identify-packaging-skippy-release.sh` to check the current pin.
- **Docker images and npm.** The December 10, 2026 rehearsal sent an authenticated
  repository dispatch from MeshLLM `main` to `mesh-packaging` using the published
  `v0.81.0-rc.2` assets and the Skippy `v0.80.11` catalog. The receiver passed
  44 validation jobs, including native packages, Docker images, Homebrew and
  npm install and startup checks. All publication jobs were skipped. The
  receipt binds the RC2 asset inventory and Skippy catalog digests to both runs
  via correlation ID `mesh-48476917841-1`.
  [Producer run](https://github.com/Mesh-LLM/mesh-llm/actions/runs/48476917841) ·
  [Receiver run](https://github.com/Mesh-LLM/mesh-packaging/actions/runs/48476970914) ·
  [Receipt](https://github.com/Mesh-LLM/mesh-packaging/actions/runs/48476970914/artifacts/16370261474)

The release workflow also checks the packaged hosts and pinned runtime before
publication:

- **Host imports and glibc floor.** `scripts/check-host-imports.sh` refuses a
  host that links CUDA, ROCm, Vulkan, Metal, ggml or llama, or requires glibc
  above the Linux floor. The archive's `host-imports.json` records the SHA-256
  of the signed host and must match the report regenerated from the unpacked
  binary. The Linux x86_64 and ARM64 checks passed on the packaged hosts in
  the [v0.81.0-rc.2 release run](https://github.com/Mesh-LLM/mesh-llm/actions/runs/47430924303/attempts/2).
  The Windows check reads imports with `llvm-objdump` from Rust's
  `llvm-tools-preview` component.
- **The pinned Skippy source must remain available.** The build fetches the
  pinned Skippy commit from `https://github.com/Mesh-LLM/skippy` and builds
  the runtime from source; a published release runtime is used only when the
  pinned commit is a release.
- **`runtime_download_gate`** runs the runtime download tests, including the
  check that refuses an archive whose runtime differs from its catalog entry.

### GPU host smokes

On Windows with an RTX 4070 Ti, the host downloaded the CUDA 13 runtime of Skippy
0.80.5 and answered on the GPU. The Windows ROCm runtime lists gfx1100 to gfx1102,
gfx1151, gfx1200, and gfx1201. Catalog selection has unit tests, and Metal has
been exercised on a Mac. Skippy qualifies its own runtimes.

#### ROCm smoke receipt

The December 9, 2026 smoke passed on Linux x86_64 with a Radeon 8060S (`gfx1151`)
and ROCm 7.2.4. The lab built [MeshLLM commit `36b1978054cc10fb58c0cc16495869ed677318a7`](https://github.com/Mesh-LLM/mesh-llm/commit/36b1978054cc10fb58c0cc16495869ed677318a7)
using `just mesh` and installed the [published Skippy v0.80.13 ROCm archive](https://github.com/Mesh-LLM/skippy/releases/download/v0.80.13/skippy-v0.80.13-linux-x86_64-rocm.tar.gz)
into an empty runtime cache. The [Skippy pin upgrade](https://github.com/Mesh-LLM/mesh-llm/pull/3327)
landed on `main` with the same Skippy release. The archive digest matches the
[published checksum](https://github.com/Mesh-LLM/skippy/releases/download/v0.80.13/skippy-v0.80.13-linux-x86_64-rocm.tar.gz.sha256).

| Evidence | Result |
| --- | --- |
| SHA-256 of the tested MeshLLM binary | `785db61c30bbcbd5a5461dc8414940fd53f2e43800e08b5e674468537472d067` |
| SHA-256 of the Skippy ROCm archive | `638914782897090ef1b901ea1067a0564b37ef34b460c34014a4a20834b9269c` |
| AMD GPU use | The serving process mapped the installed `libggml-hip.so` and `libamdhip64.so` and held open the AMD compute and render devices. |
| Completion | One successful chat completion with nonempty text and 12 generated tokens. |

## Dispatch

Merge a pull request that sets the new version first (run
`scripts/release-version.sh v0.81.0` and commit the result), as for 0.79.0 and
0.80.0. The rules on `main` require a pull request, and the workflow's token
may not bypass them, so the workflow cannot push the version commit itself.
With the version already on `main` it has nothing to commit and carries on.

```bash
just release v0.81.0            # real release, from main
just release v0.81.0-rc.1       # publishes as a GitHub prerelease
just release v0.81.0 --canary   # rehearsal: builds, packages and runs CPU host smokes; publishes nothing
```

`scripts/release.sh` dispatches `release.yml` on `main` using `version` and
`canary`. On protected `main`, the runtime download gate and SDK jobs use
Depot when both `DEPOT_RUNNERS_ENABLED` and `DEPOT_PRODUCTION_RUNNERS_ENABLED`
are true. GitHub-hosted runners build and sign the host archives and publish
the release.

After the [protected Depot rehearsal](.agents/skills/manage-ci/references/current-inventory.md#depot-placement-and-rollback)
passes, a maintainer can authorize this non-publishing release canary while
production Depot placement is still off:

```bash
gh workflow run release.yml --ref main -f version=v0.81.0 -f canary=true -f depot_canary=true
```

If a release is waiting for a Depot runner, cancel the blocked run first to
free the release concurrency group. Set `DEPOT_RUNNERS_ENABLED=false` and
start a fresh run without `depot_canary` to use GitHub-hosted runners.

The workflow then:

1. **Prepares the source.** It sets the version with
   `scripts/release-version.sh`, commits `<tag>: prepare release source`, and
   pushes it to `main` if the version update changes tracked files. The
   version pull request prepares those files before dispatch. A canary leaves
   `main` alone.
2. **Builds each platform.** It builds that platform's default runtime from
   source at the pinned Skippy commit with `scripts/build-skippy-runtime.sh`,
   builds the host with `just release-build`, signs and packages it with
   `just release-bundle`, then unpacks the archive it will publish and checks
   the signature, the signed commit and target, that the host links no
   inference backend and stays within the Linux glibc floor, that
   `host-imports.json` in the archive describes that exact host, and a short
   CPU inference request from the Linux x86_64, macOS and Windows hosts. The
   macOS smoke builds a CPU runtime from the pinned source and installs it from
   its directory into a private cache; Windows uses the CPU runtime in its
   archive. Linux arm64 is checked for packaging, signatures and imports
   without repeating inference.
3. **Builds the SDKs**, each in its own job: the Swift XCFramework and
   `Package.swift`, the Kotlin native library for three targets, and the Node
   addons for four. Each Node target installs and imports both npm packages.
   The release includes the embedded addon archive and the exact client tarball
   tested on that target (`mesh-llm-sdk-client-<version>-<target>.tgz`), each
   with a SHA-256 checksum.
4. **Publishes.** It verifies every checksum, adds the compatibility archive
   names, pushes the tag and creates the GitHub release with generated notes.

The tag is one commit past `main`. That commit adds `Package.swift` for the
published XCFramework, the generated Swift binding and the console assets for
the SDK packages, because Swift Package Manager reads them from the tagged
source.

Crates are not published to crates.io by this workflow, and there is no
rolling preview.

## Compatibility archive names

For one transition release only, the Linux and Windows host archives are also
published under the CUDA, ROCm and Vulkan archive names that 0.80.0 used
(`-cuda-12`, `-cuda-13`, `-rocm`, `-vulkan`) where Skippy publishes the
matching runtime. A 0.80.0 install on one of those GPU machines
asks for those names when it updates.

Each one is a byte-for-byte copy of the plain host archive. It is not a GPU
build: it bundles the CPU runtime and says so in its manifest. After the
update, the host downloads the recommended GPU runtime from Skippy when it is
online. A machine that runs offline or with downloads turned off needs a
matching GPU runtime installed first (`mesh-llm runtime install`), otherwise it
runs on CPU. The update does not keep the old GPU runtime.

If your 0.80.0 installation sets `MESH_LLM_VULKAN_AVAILABLE=1` because
`vulkaninfo` is unavailable, rename the variable to `SKIPPY_VULKAN_AVAILABLE=1`
in your shell or service environment before restarting the upgraded host.

The [Windows updater tests](https://github.com/Mesh-LLM/mesh-llm/actions/runs/47864729579/job/146788672855)
exercise the PowerShell handoff while a live process holds the installed host
open. They verify replacement after that process exits, rollback after a
partial swap, and preservation of recovery files when rollback fails.

In the [manual end-to-end test](https://github.com/Mesh-LLM/mesh-llm/pull/3239),
a Windows 11 installation updated from 0.80.0 to a test 0.80.99 release through
its `-cuda-13` compatibility name and served requests afterward. The test ran
with and without a running node.

Remove the step `Offer supported 0.80.0 GPU archive names`
from `release.yml` after that release.

## Prerequisites

- Repository secrets `MESH_RELEASE_ATTESTATION_SIGNING_KEY_FILE` and
  `MESH_RELEASE_ATTESTATION_PUBLIC_KEY_FILE` (below).
- Repository secret `MESH_LLM_POSTHOG_KEY` (optional, below).
- A Skippy commit reachable from the pinned repository, normally on `main`,
  whose package version (`skippy-native-runtime` in `Cargo.lock`) is the
  runtime release. Hosts download GPU runtimes from that Skippy release and
  never reuse one cached by an earlier Skippy; a host upgraded without network
  access needs a matching runtime supplied first
  (`MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR`). The optional packaging dispatch
  additionally requires a published Skippy release at the exact pinned commit.
- `gh` authenticated with permission to dispatch workflows on `main`.

## Release Attestation Signing Keys

The release workflow signs each packaged `mesh-llm` executable with these
repository Actions secrets. A release fails if either is missing; a canary
packages unsigned without them.

- `MESH_RELEASE_ATTESTATION_SIGNING_KEY_FILE`
- `MESH_RELEASE_ATTESTATION_PUBLIC_KEY_FILE`

The secret values are the full JSON contents of the release-attestation private
and public key files, not paths to files. Generate a production keypair with:

```bash
umask 077
mkdir -p /tmp/mesh-release-attestation
cargo run -q -p mesh-llm-release-attestation -- generate-keypair \
  --private-key-out /tmp/mesh-release-attestation/mesh-release-attestation-private-key.json \
  --public-key-out /tmp/mesh-release-attestation/mesh-release-attestation-public-key.json
```

Store the keypair in 1Password before adding or rotating GitHub secrets. The
production release-attestation keypair lives in the `mesh-llm` vault as
`GitHub Actions Release Attestation Signing Keys`, with fields named exactly
after the GitHub Actions secrets above.

Set or rotate the repository secrets from the generated files with:

```bash
gh secret set MESH_RELEASE_ATTESTATION_SIGNING_KEY_FILE \
  --app actions \
  < /tmp/mesh-release-attestation/mesh-release-attestation-private-key.json

gh secret set MESH_RELEASE_ATTESTATION_PUBLIC_KEY_FILE \
  --app actions \
  < /tmp/mesh-release-attestation/mesh-release-attestation-public-key.json
```

After publishing, verify at least one packaged release archive by extracting it
and running:

```bash
cargo run -p mesh-llm-release-attestation -- inspect \
  --binary /tmp/test-bundle/mesh-llm \
  --public-key-file /tmp/mesh-release-attestation/mesh-release-attestation-public-key.json \
  --json
```

The reported status must be `valid`, and `commit` and `target_triple` must be
the release commit and the archive's Rust target. A `missing` status means the bundle was
published without an embedded release-attestation footer. An `invalid` status
means a footer was present, but signature verification failed.

## Building a release archive locally

```bash
export MESH_LLM_NATIVE_RUNTIME_DIR=/path/to/a/skippy/runtime   # holds manifest.json
just release-build
just release-bundle v0.81.0 dist
```

Set the two `MESH_RELEASE_ATTESTATION_*_KEY_FILE` variables to key file paths,
and `MESH_RELEASE_COMMIT` to the full commit, to sign the host. Without them
the archive is unsigned. To run a model through the packaged host:

```bash
MESH_LLM_BIN=unpacked/mesh-bundle/mesh-llm \
  scripts/ci-smoke-test.sh unpacked/mesh-bundle/native-runtimes model.gguf
```

## Analytics key

Release binaries report anonymous usage only when `MESH_LLM_POSTHOG_KEY` is
present at compile time. The release workflow supplies it from the
`MESH_LLM_POSTHOG_KEY` repository secret; `scripts/build-host.sh` prints
whether a key was present (never the key itself), so a release log confirms
it. A build without the secret is valid and reports nothing unless someone sets
`MESH_LLM_POSTHOG_KEY` in the environment at run time, which is the documented
self-hosting path.

Skippy's engine events (`generation`, `model_load`, `host_profile`) go to
Skippy's own analytics project, keyed the same way by `SKIPPY_POSTHOG_KEY`
from the `SKIPPY_POSTHOG_KEY` repository secret. They are sent only when
mesh-llm's own reporting is on, under its consent and install identifier.

Forks build without the secret and therefore never report. See
`mesh/docs-site/content/reference/analytics.mdx` for the collected surface and the
opt-out, and `crates/mesh-llm-analytics/README.md` for the design.
