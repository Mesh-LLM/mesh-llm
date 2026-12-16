# MeshLLM CI inventory

What is checked in under `.github/`. Update this file in the same change as a
workflow. Every job runs on a GitHub-hosted runner; there are no self-hosted
runners.

## Workflows

| File | Starts on | What it does |
|---|---|---|
| `ci.yml` | pull request (opened, synchronize, reopened, edited), push to `main`, manual with optional `skippy_ref` | Lint, Rust tests, dependency advisories, console and public website checks, CPU host smokes on Linux, macOS and Windows |
| `release.yml` | manual with `version` and `canary` | Builds, signs, checks and publishes a release |
| `packaging-inventory.yml` | manual with a published Mesh tag and full tag commit | Uploads an immutable inventory fixture and can dispatch a no-publish rehearsal for a prerelease |
| `website-pages.yml` | push to `main` touching `mesh/docs-site`, installers, crates or build files; manual | Builds the Nextra docs site (`mesh/docs-site`), retains recently replaced fingerprinted assets from the deployed manifest, adds the crate API docs and deploys it to GitHub Pages |
| `fly-deploy-console.yml` | manual with optional `ref` | Deploys the console app to Fly |
| `docker.yml` | manual | Checks `mesh/deploy/docker/Dockerfile.client` with `docker buildx build --check` |
| `pr_auto_assign.yml` | `pull_request_target` | Assigns pull requests |
| `stale-prs.yml` | daily at 00:00 UTC; manual | Warns on and closes stale pull requests |

## `ci.yml` jobs

| Job | Runner | Command |
|---|---|---|
| Select Skippy revision | `ubuntu-24.04` | Parse/resolve once; share temporary manifest/lockfile for overrides |
| Lint | `ubuntu-24.04` | `just lint --locked`, Node.js 24.20.0 for the SDK tests |
| Test | `ubuntu-24.04`, `macos-15`, `windows-2022` | `just test-rust --locked --no-fail-fast`; on Windows, also verifies portable ZIP entry names with Windows PowerShell. Windows sets `ORT_CACHE_DIR` under `RUNNER_TEMP` and prepares the ONNX Runtime build script's `examples` and `deps` output directories on the build volume. |
| Console | `ubuntu-24.04` | `just test-ui` |
| Dependency advisories | `ubuntu-24.04` | `just deny`: RustSec vulnerabilities and yanked crates in `Cargo.lock`, policy in `deny.toml`; waits for Skippy selection and downloads the exact temporary manifest/lockfile artifact for test-only overrides. `scripts/check-dalek-exception.sh` keeps its curve25519-dalek exception to 4.1.3 |
| Public website | `ubuntu-24.04` | `scripts/ci-website.sh` |
| Inference smoke (CPU) | `ubuntu-24.04` | `scripts/ci-skippy-runtime.sh` builds the runtime from the selected Skippy source; `just mesh`, `just smoke`, `scripts/ci-two-node-client-serving-smoke.sh`, `scripts/ci-host-loss-smoke.py` (two hosts and a client; the host serving a streamed answer is killed mid-stream), `scripts/ci-two-node-split-smoke.py` (a pinned public layer package split across two serving nodes, restored from the Actions cache), `scripts/ci-split-stage-loss-smoke.py` (the same split; the other stage owner is killed mid-stream and the coordinator must serve again), `just test-with-runtime --locked` |
| CPU host smoke | `macos-15`, `windows-2022`, `windows-11-arm` | Pinned runs only: `just build backend=cpu` builds the host with its adjacent source-built CPU runtime, then `scripts/ci-cpu-host-smoke.py --adjacent-runtime` uses it with an empty cache. |
| PR / Quality, Linux, macOS, Windows, Website | `ubuntu-24.04` | All eight prerequisite jobs succeeded, selected pin (no override), and current PR description has no override |

`just lint` is `cargo fmt --all -- --check`, Clippy on the workspace with
warnings denied, a separate Clippy and dependency-graph check for the client-only Node addon
(including accepted and rejected Cargo trees in `scripts/tests/node-client-deps-test.sh`),
the SDK contract and Node tests (including platform-specific client packaging), ShellCheck on `scripts/*.sh`, `scripts/tests/*.sh` and
`mesh/scripts/*.sh`, and the script tests in `scripts/tests/`.

For overrides, the selection job freezes a Git SHA plus a temporary root
`Cargo.toml` and `Cargo.lock` in a three-day artifact. Lint, all OS tests,
the website CLI generator and Linux smoke download that exact artifact ID
and retain `--locked`. Ordinary runs use the committed files. Smoke checks out
the selected Skippy source and builds a CPU runtime from it at the selected
commit. The test model is SHA-256 checked and cached. Compiler caching uses
sccache's GitHub backend; override runtimes are not placed in a shared runtime
cache.

The workflow has `contents: read`; the required-check job also has
`pull-requests: read` to check the current description using `GITHUB_TOKEN`.
It uses no configured secret or variable. A PR cancels its earlier run.
The existing five `PR / ...` names remain the required checks; they deliberately
fail for test-only overrides even when all tests pass. No ruleset change is
needed for repositories already requiring those five names.

The macOS and Windows CPU host smokes run only against the committed pin.
Override runs skip that matrix rather than compile hosts against a different
Skippy revision. All five required PR checks still require it, and the public
website job, to pass in the fresh pinned run before merging.

## `release.yml` jobs

| Job | Runner | What it does |
|---|---|---|
| `release_readiness` | `ubuntu-24.04` | Validates the dispatch ref and version, blocks stable releases with missing checks, and warns for prereleases and canaries |
| `metadata` | `ubuntu-24.04` | Prepares the release source and tag (`contents: write`) |
| `runtime_download_gate` | `ubuntu-24.04` | Refuses runtimes that differ from their catalog entry |
| `build` | `macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm`, `windows-2022`, `windows-11-arm` | Builds, stamps, packages and checks one host archive per platform |
| `swift_sdk` | `macos-15` | Swift SDK artifact |
| `kotlin_sdk` | `macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm` | Kotlin SDK native libraries |
| `node_sdk` | `macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm`, `windows-2022` | Both Node SDK builds, installed tarball checks, embedded addon archives and client npm tarballs with per-target checksums |
| `publish` | `ubuntu-24.04` | Publishes the GitHub release (`contents: write`); skipped for a canary |
| `dispatch_packaging_release` | `ubuntu-24.04` | For an opted-in stable release, dispatches mesh-packaging with both release identities |
| `await_packaging_release` | `ubuntu-24.04` | Verifies the resulting packaging receipt against the dispatched identities |

The publish job calls `scripts/create-compatibility-aliases.sh` for the
0.80.0 CUDA, ROCm and Vulkan archive names. The aliases rely on GPU packages
from Skippy.
The build matrix uses `scripts/release-skippy-runtime.sh` to build and select
each platform's default runtime from the pinned Skippy commit. Short CPU host
smokes run on Linux x86_64, macOS and Windows. Linux arm64 validates its archive
without repeating inference. The script gives the macOS smoke the CPU bundle
directory to install into a private cache. Windows uses its adjacent archive
runtime.
The [GPU host smoke results](../../../../RELEASE.md#gpu-host-smokes) include
the passing CUDA test and the [ROCm receipt for Skippy v0.80.13](../../../../RELEASE.md#rocm-smoke-receipt),
the version pinned on `main` by [MeshLLM #3327](https://github.com/Mesh-LLM/mesh-llm/pull/3327).
Skippy owns runtime backend qualification.

Runs of this workflow do not cancel each other. See `RELEASE.md` for the steps
and for what is not yet checked. Apart from local runs of its scripts, this
workflow has not run on GitHub in its present form.

## Other workflows

- `website-pages.yml`: the workflow has `contents: read` and `packages: read`.
  `build` runs on `ubuntu-24.04` inside the container
  `ghcr.io/mesh-llm/mesh-llm-cuda-runner`, pinned by digest; a manual run
  builds only from `refs/heads/main`. `deploy` then runs with `pages: write`
  and `id-token: write` in the `Public Website` environment. Its checkout does
  not set `persist-credentials: false`.
- `fly-deploy-console.yml`: one job on `ubuntu-24.04` in the `fly-console`
  environment. Its checkout does not set `persist-credentials: false`.
- `pr_auto_assign.yml`: one job with `issues: write` and `pull-requests: write`.
- `stale-prs.yml`: one job with `issues: write` and `pull-requests: write`.

Every other checkout sets `persist-credentials: false`, including the two
`release.yml` jobs that push; they push with an explicit token URL.

## Local action

`.github/actions/setup` installs stable Rust with `rustfmt`, `clippy` and
`llvm-tools-preview`, sccache v0.16.0, `just`, the Linux build packages
(including `mold`, `lld`, `jq`), and `lld` on macOS. Windows uses the pinned
Just package for its architecture. Windows ARM64 also verifies the Rust host target.

## Secrets and variables

| Name | Kind | Used by |
|---|---|---|
| `MESH_RELEASE_ATTESTATION_SIGNING_KEY_FILE` | secret | `release.yml` |
| `MESH_RELEASE_ATTESTATION_PUBLIC_KEY_FILE` | secret | `release.yml` |
| `MESH_LLM_POSTHOG_KEY` | secret | `release.yml` (compiled into release binaries) |
| `SKIPPY_POSTHOG_KEY` | secret | Release host build only |
| `MESH_AGENT_IMAGES_DISPATCH_TOKEN` | secret | `release.yml`, optional dispatch in `packaging-inventory.yml` (Contents write and Actions read on `Mesh-LLM/mesh-packaging`) |
| `GITHUB_TOKEN` | built in | `release.yml` |
| `FLY_API_TOKEN` | secret | `fly-deploy-console.yml` |
| `MESH_PACKAGING_DISPATCH` | variable | `release.yml` (keep off until the two-repository dry run passes) |
| `STALE_PR_DAYS`, `STALE_PR_WARNING_DAYS` | variables | `stale-prs.yml` |

Names only. Never record a value here.

## Environments

`Public Website` (GitHub Pages) and `fly-console`.
