# CI

The workflows are plain. Keep them that way.

- `ci.yml` runs on every pull request and on main: lint, Rust tests on Linux,
  macOS and Windows, dependency advisories (`just deny`), console and public
  website checks, Linux CPU inference, mesh routing, host-loss, two-node split and split stage-loss smokes,
  and CPU host smokes on macOS and Windows.
- `release.yml` builds, packages, signs and publishes a release.
- Depot is restricted to protected `main`. `DEPOT_RUNNERS_ENABLED` permits
  rehearsals and explicit Depot release canaries. Regular main CI and release
  jobs also require `DEPOT_PRODUCTION_RUNNERS_ENABLED`. See the manage-ci
  inventory for the runner-group allowlist, rollout and rollback.
- Dispatch `depot-rehearsal.yml` from protected `main` to verify runner access
  and the Swift release build. PR checks use GitHub-hosted runners.
- Each job calls a `just` recipe or a script under `scripts/`. Put logic there,
  where it can be run locally, not in workflow YAML.
- Skippy is built, tested and released in its own repository. Do not add Skippy
  source, GPU runtimes or Skippy tests here. The CPU smokes build the runtime
  from the selected Skippy commit, which normally tracks Skippy `main` and has
  no published release runtime. Test-only overrides skip the macOS/Windows smokes;
  fresh pinned CI must pass them.
- Pin every action to a full commit SHA. Run `actionlint` before pushing.
