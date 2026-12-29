#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fixture="$work/mesh with spaces"
mkdir -p "$fixture/scripts" "$work/bin"
release="$fixture/scripts/release-skippy-runtime.sh"
cp "$root/scripts/release-skippy-runtime.sh" "$release"

cat >"$fixture/scripts/build-skippy-runtime.sh" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == --profile && "$2" == release && "$3" == --backend && "$5" == --from-source ]]
backend="$4"
target=""
if [[ $# -gt 5 ]]; then
    [[ "$6" == --target && "$7" == aarch64-pc-windows-msvc ]]
    target="$7/"
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="$root/target/${target}release/native-runtimes"
printf '%s\n' "$backend" >>"$BUILD_LOG"
echo "builder diagnostics"
bundle() {
    mkdir -p "$output/$1"
    printf '{"runtime":{"backend":{"kind":"%s"}}}\n' "$2" >"$output/$1/manifest.json"
}
mkdir -p "$output"
case "${FIXTURE_LAYOUT:-one}" in
    one) bundle "$backend-bundle" "$backend" ;;
    mixed)
        bundle "$backend-bundle" "$backend"
        bundle other vulkan
        ;;
    duplicate)
        bundle "$backend-bundle" "$backend"
        bundle second "$backend"
        ;;
    wrong) bundle other vulkan ;;
    missing) ;;
esac
STUB

cat >"$work/bin/cygpath" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == -w && -f "$2/manifest.json" ]]
printf 'windows:%s\n' "$2"
STUB

cat >"$work/bin/test-python" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ "$1" == */scripts/ci-cpu-host-smoke.py && "$2" == "unpacked host" && "$3" == "test model.gguf" ]]
shift 3
printf '%s\n' "$@" >"$SMOKE_LOG"
STUB

chmod +x "$fixture/scripts/build-skippy-runtime.sh" "$work/bin/"*
export PATH="$work/bin:$PATH" BUILD_LOG="$work/build.log" SMOKE_LOG="$work/smoke.log"
native="$fixture/target/release/native-runtimes"
arm="$fixture/target/aarch64-pc-windows-msvc/release/native-runtimes"

assignment="$(RUNNER_OS=macOS "$release" build metal aarch64-apple-darwin)"
[[ "$assignment" == "MESH_LLM_NATIVE_RUNTIME_DIR=$native/metal-bundle" ]]

assignment="$(RUNNER_OS=Windows "$release" build cpu aarch64-pc-windows-msvc)"
[[ "$assignment" == "MESH_LLM_NATIVE_RUNTIME_DIR=windows:$arm/cpu-bundle" ]]

RUNNER_OS=macOS FIXTURE_LAYOUT=mixed "$release" smoke test-python "unpacked host" "test model.gguf"
[[ "$(cat "$SMOKE_LOG")" == "$(printf '%s\n' --runtime-dir "$native/cpu-bundle")" ]]
[[ -f "$native/cpu-bundle/manifest.json" ]]

: >"$BUILD_LOG"
RUNNER_OS=Windows "$release" smoke test-python "unpacked host" "test model.gguf"
[[ "$(cat "$SMOKE_LOG")" == --adjacent-runtime && ! -s "$BUILD_LOG" ]]

for layout in missing wrong duplicate; do
    rm -rf "$native"
    : >"$SMOKE_LOG"
    if RUNNER_OS=macOS FIXTURE_LAYOUT="$layout" \
        "$release" smoke test-python "unpacked host" "test model.gguf" >"$work/failure.log" 2>&1; then
        echo "macOS smoke accepted the $layout CPU runtime fixture" >&2
        exit 1
    fi
    expected="no cpu runtime bundle"
    [[ "$layout" != duplicate ]] || expected="found multiple cpu runtime bundles"
    grep -Fq "$expected" "$work/failure.log"
    [[ ! -s "$SMOKE_LOG" ]]
done

echo "release Skippy runtime: ok"
