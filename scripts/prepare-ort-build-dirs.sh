#!/usr/bin/env bash
# Create the directories the ONNX Runtime build script copies its shared
# library into.
#
# `ort-sys` links ONNX Runtime dynamically and, while its build script runs,
# places the runtime library next to the binaries that will load it. It derives
# that location as `ancestors().nth(3)` of its own `OUT_DIR`, then writes into
# it plus `examples/` and `deps/` beneath it. Cargo's current build directory
# layout is `<target>/<profile>/build/<package>/<hash>/out`, so that location is
# `<target>/<profile>/build` — not the profile directory. The older
# `<target>/<profile>/build/<package>-<hash>/out` layout resolves one level up.
# Either way the build script writes into all three directories unconditionally
# and fails when one is missing, which a clean build tree does not have for
# `examples/`. Creating them first keeps a first build of a fresh checkout from
# failing inside a dependency we do not own.
#
# Usage: scripts/prepare-ort-build-dirs.sh [profile...]
#
# Profiles default to `debug release`. Builds that pass `--target <triple>` are
# covered for every target directory that already exists; a Windows build
# creates its own directories because it resolves the target itself.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Cargo resolves a relative `CARGO_TARGET_DIR` against the directory it runs in;
# without one it uses `<workspace root>/target`.
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"

profiles=("$@")
if ((${#profiles[@]} == 0)); then
    profiles=(debug release)
fi

roots=("$TARGET_DIR")
# `--target <triple>` nests builds under `<target-dir>/<triple>/<profile>`.
for triple_dir in "$TARGET_DIR"/*-*-*/; do
    [[ -d "$triple_dir" ]] && roots+=("${triple_dir%/}")
done

for root in "${roots[@]}"; do
    for profile in "${profiles[@]}"; do
        mkdir -p \
            "$root/$profile/examples" \
            "$root/$profile/deps" \
            "$root/$profile/build/examples" \
            "$root/$profile/build/deps"
    done
done

# Keep the ONNX Runtime download cache on the build volume, so the build script
# can link the runtime instead of copying it across drives.
if [[ "${RUNNER_OS:-}" == "Windows" && -n "${RUNNER_TEMP:-}" && -n "${GITHUB_ENV:-}" ]]; then
    printf 'ORT_CACHE_DIR=%s\n' "$RUNNER_TEMP/ort-cache" >> "$GITHUB_ENV"
fi
