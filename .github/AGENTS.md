# CI

The workflows are plain. Keep them that way.

- `ci.yml` runs on every pull request and on main: lint, Rust tests on Linux,
  macOS and Windows, dependency advisories (`just deny`), console and public
  website checks, Linux CPU inference, mesh routing and two-node split smokes,
  and CPU host smokes on macOS and Windows.
- `release.yml` builds, packages, signs and publishes a release.
- `DEPOT_RUNNERS_ENABLED` selects Depot for eligible main CI and release jobs.
  See the manage-ci inventory for runner placement and rollback.
- `depot-rehearsal.yml` verifies runner access and the Swift release build for
  same-repository pull requests labeled `ci:canary`.
- Each job calls a `just` recipe or a script under `scripts/`. Put logic there,
  where it can be run locally, not in workflow YAML.
- Skippy is built, tested and released in its own repository. Do not add Skippy
  builds, GPU runtimes or Skippy tests here. CPU smokes use the pinned release;
  only the Linux smoke builds a named Skippy ref from source. Test-only overrides
  skip the macOS/Windows package-install smokes; fresh pinned CI must pass them.
- Pin every action to a full commit SHA. Run `actionlint` before pushing.
