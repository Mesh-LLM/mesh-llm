# MeshLLM CI inventory

What is checked in under `.github/`. Update this file in the same change as a
workflow.

## Workflows

| File | Starts on | What it does |
|---|---|---|
| `ci.yml` | pull request (opened, synchronize, reopened, edited), push to `main`, manual with optional `skippy_ref` | Lint, Rust tests, dependency advisories, console and public website checks, CPU host smokes on Linux, macOS and Windows |
| `depot-rehearsal.yml` | same-repository PR to `main` labeled `ci:canary`, with Depot enabled | Build and verify the four-target Swift XCFramework on Depot and test setup on all four other Depot labels |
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
| Lint | `ubuntu-24.04` / Depot 8 vCPU | `just lint --locked` |
| Test | `ubuntu-24.04` / Depot 8 vCPU, `macos-15` / Depot, `windows-2022` / Depot 8 vCPU | `just test-rust --locked --no-fail-fast`; on Windows, also verifies portable ZIP entry names with Windows PowerShell |
| Console | `ubuntu-24.04` / Depot 4 vCPU | `just test-ui` |
| Dependency advisories | `ubuntu-24.04` | `just deny`: RustSec vulnerabilities and yanked crates in `Cargo.lock`, policy in `deny.toml`; `scripts/check-dalek-exception.sh` keeps its curve25519-dalek exception to 4.1.3 |
| Public website | `ubuntu-24.04` / Depot 8 vCPU | `scripts/ci-website.sh` |
| Inference smoke (CPU) | `ubuntu-24.04` / Depot 8 vCPU | Download release runtime or `scripts/ci-skippy-runtime.sh`; `just mesh`, `just smoke`, `scripts/ci-two-node-client-serving-smoke.sh`, `scripts/ci-two-node-split-smoke.py` (a pinned public layer package split across two serving nodes, restored from the Actions cache), `just test-with-runtime --locked` |
| CPU host smoke | `macos-15` / Depot, `windows-2022`, `windows-11-arm` | Pinned runs only: `scripts/ci-cpu-host-smoke.py` installs and uses the published CPU runtime. Windows ARM64 also exercises `just build backend=cpu` and starts with its adjacent runtime and an empty cache. |
| PR / Quality, Linux, macOS, Windows, Website | `ubuntu-24.04` | All eight prerequisite jobs succeeded, selected pin (no override), and current PR description has no override |

`just lint` is `cargo fmt --all -- --check`, Clippy on the workspace with
warnings denied, ShellCheck on `scripts/*.sh`, `scripts/tests/*.sh` and
`mesh/scripts/*.sh`, and the script tests in `scripts/tests/`.

For overrides, the selection job freezes a Git SHA plus a temporary root
`Cargo.toml` and `Cargo.lock` in a three-day artifact. Lint, all OS tests,
the website CLI generator and Linux smoke download that exact artifact ID
and retain `--locked`. Ordinary runs use the committed files. Only override smoke checks out `.deps/skippy` and
builds a CPU runtime; ordinary smoke downloads the pinned release runtime.
The test model is SHA-256 checked and cached. Compiler caching uses sccache's
GitHub backend; override runtimes are not placed in a shared runtime cache.

The workflow has `contents: read`; the required-check job also has
`pull-requests: read` to check the current description using `GITHUB_TOKEN`.
It uses `DEPOT_RUNNERS_ENABLED` for placement. A PR cancels its earlier run.
The existing five `PR / ...` names remain the required checks; they deliberately
fail for test-only overrides even when all tests pass. No ruleset change is
needed for repositories already requiring those five names.

The macOS and Windows CPU install/serving smokes run only against the pinned
release: an arbitrary source revision has no published packages to install.
Override runs skip that matrix rather than compile hosts against a different
Skippy revision. All five required PR checks still require it, and the public
website job, to pass in the fresh pinned run before merging.

## `release.yml` jobs

| Job | Runner | What it does |
|---|---|---|
| `release_readiness` | `ubuntu-24.04` | Validates the dispatch ref and version, blocks stable releases with missing checks, and warns for prereleases and canaries |
| `metadata` | `ubuntu-24.04` | Prepares the release source and tag (`contents: write`) |
| `runtime_download_gate` | `ubuntu-24.04` / Depot 4 vCPU | Refuses runtimes that differ from their catalog entry |
| `build` | `macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm`, `windows-2022`, `windows-11-arm` | Builds, stamps, packages and checks one host archive per platform |
| `swift_sdk` | `macos-15` / Depot | Swift SDK artifact |
| `kotlin_sdk` | `macos-15` / Depot, `ubuntu-24.04` / Depot 8 vCPU, `ubuntu-24.04-arm` / Depot 4 vCPU | Kotlin SDK native libraries |
| `node_sdk` | `macos-15` / Depot, `ubuntu-24.04` / Depot 8 vCPU, `ubuntu-24.04-arm` / Depot 4 vCPU, `windows-2022` / Depot 8 vCPU | Node SDK addons |
| `publish` | `ubuntu-24.04` | Publishes the GitHub release (`contents: write`); skipped for a canary |
| `dispatch_packaging_release` | `ubuntu-24.04` | For an opted-in stable release, dispatches mesh-packaging with both release identities |
| `await_packaging_release` | `ubuntu-24.04` | Verifies the resulting packaging receipt against the dispatched identities |

The publish job calls `scripts/create-compatibility-aliases.sh` for the
0.80.0 CUDA, ROCm and Vulkan archive names. The aliases rely on GPU packages
from the pinned Skippy release.
The build matrix runs short CPU host smokes on Linux x86_64, macOS and Windows.
Linux arm64 validates its archive without repeating inference. The macOS and
Windows smokes install the pinned Skippy CPU package into a private cache.
The [GPU host smoke results](../../../../RELEASE.md#gpu-host-smokes) include
the passing CUDA test and the [ROCm receipt for Skippy v0.80.13](../../../../RELEASE.md#rocm-smoke-receipt),
the version pinned on `main` by [MeshLLM #3327](https://github.com/Mesh-LLM/mesh-llm/pull/3327).
Skippy owns runtime backend qualification.

Runs of this workflow do not cancel each other. See `RELEASE.md` for the steps
and for what is not yet checked.

## Depot placement and rollback

Depot placement requires `DEPOT_RUNNERS_ENABLED=true` on
`Mesh-LLM/mesh-llm` at `refs/heads/main`. For CI, this means pushes and
manual runs with no Skippy override. A manual release from `main` uses the
same switch for the gate and SDK builds, including canaries.

The labels are `depot-ubuntu-24.04-4`, `depot-ubuntu-24.04-8`,
`depot-ubuntu-24.04-arm-4`, `depot-macos-15`, and
`depot-windows-2022-8`. The GitHub runner group must grant MeshLLM access.
If it uses selected workflows, include these exact refs:

- `Mesh-LLM/mesh-llm/.github/workflows/ci.yml@refs/heads/main`
- `Mesh-LLM/mesh-llm/.github/workflows/release.yml@refs/heads/main`

The PR rehearsal also needs runner access from `depot-rehearsal.yml`. It has
read-only repository permissions, and the Swift job uploads its archive and
SwiftPM manifest as a three-day Actions artifact. It shares the
`prepare-swift-release` action with production and remains independent of
the required PR checks.

If a runner is unavailable, set `DEPOT_RUNNERS_ENABLED=false` and start
a fresh run. That selects the GitHub labels listed in the job tables.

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
| `DEPOT_RUNNERS_ENABLED` | variable | `ci.yml` and `release.yml` runner placement |
| `MESH_PACKAGING_DISPATCH` | variable | `release.yml` (keep off until the two-repository dry run passes) |
| `STALE_PR_DAYS`, `STALE_PR_WARNING_DAYS` | variables | `stale-prs.yml` |

Names only. Never record a value here.

## Environments

`Public Website` (GitHub Pages) and `fly-console`.
