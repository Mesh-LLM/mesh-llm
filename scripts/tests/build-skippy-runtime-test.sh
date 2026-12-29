#!/usr/bin/env bash
# Reuse a validated source runtime offline and distinguish CUDA toolkit packages.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/mesh/scripts" "$work/mesh/target/debug/native-runtimes/skippy-test" "$work/bin"
cp "$root/scripts/build-skippy-runtime.sh" "$work/mesh/scripts/"
cat >"$work/mesh/scripts/skippy-source.sh" <<'EOF'
#!/bin/sh
echo 'pinned https://example.invalid/skippy.git deadbeef'
EOF
cat >"$work/mesh/scripts/skippy-pin.sh" <<'EOF'
#!/bin/sh
echo 'https://example.invalid/skippy.git deadbeef 0.80.3'
EOF
cat >"$work/mesh/scripts/fetch-skippy-runtime.sh" <<'EOF'
#!/bin/sh
printf '%s\n' "${3:-native}" >>"$FETCH_LOG"
mkdir -p "$1/skippy-test"
printf '{"schema_version":2,"runtime":{"backend":{"kind":"%s"},"release_version":"0.80.3","skippy_abi":"1"}}\n' "$2" >"$1/skippy-test/manifest.json"
EOF
cat >"$work/bin/nvcc" <<'EOF'
#!/bin/sh
echo "Cuda compilation tools, release $CUDA_TEST_MAJOR.0"
EOF
chmod +x "$work/mesh/scripts/"* "$work/bin/nvcc"
runtime="$work/mesh/target/debug/native-runtimes"
echo '{"schema_version":2,"runtime":{"backend":{"kind":"cuda"},"release_version":"0.80.3","skippy_abi":"1"}}' >"$runtime/skippy-test/manifest.json"
printf '%s\n' 'deadbeef cuda 12  ' >"$runtime/.built-from"
export PATH="$work/bin:$PATH" FETCH_LOG="$work/fetch.log" MESH_LLM_RUNTIME_FROM_SOURCE=0
CUDA_TEST_MAJOR=12 "$work/mesh/scripts/build-skippy-runtime.sh" --backend cuda >/dev/null
[[ ! -e "$FETCH_LOG" ]]
CUDA_TEST_MAJOR=13 "$work/mesh/scripts/build-skippy-runtime.sh" --backend cuda >/dev/null
[[ "$(wc -l <"$FETCH_LOG" | tr -d ' ')" == 1 ]]
[[ "$(cat "$runtime/.built-from")" == 'release deadbeef cuda 13' ]]
CUDA_TEST_MAJOR=13 "$work/mesh/scripts/build-skippy-runtime.sh" --backend cuda >/dev/null
[[ "$(wc -l <"$FETCH_LOG" | tr -d ' ')" == 1 ]]
arm_runtime="$work/mesh/target/aarch64-pc-windows-msvc/debug/native-runtimes"
MESH_LLM_RUNTIME_BACKEND='' "$work/mesh/scripts/build-skippy-runtime.sh" --profile dev --target aarch64-pc-windows-msvc >/dev/null
jq -e '.runtime.backend.kind == "cpu"' "$arm_runtime/skippy-test/manifest.json" >/dev/null
[[ "$(wc -l <"$FETCH_LOG" | tr -d ' ')" == 2 ]]
[[ "$(tail -n 1 "$FETCH_LOG")" == aarch64-pc-windows-msvc ]]
echo 'skippy runtime cache: ok'

# Exercise the Windows source path without requiring MSVC. The fake build
# checks that the short directory still contains the complete patch tree.
mkdir -p "$work/mesh/.cargo" "$work/temp dir"
checkout="$work/mesh/.deps/skippy"
mkdir -p "$checkout/llama_cpp/patches/generated"
printf 'patch\n' >"$checkout/llama_cpp/patches/0001-one.patch"
printf 'series\n' >"$checkout/llama_cpp/patches/generated/series"
printf '# checkout: %s\n' "$checkout" >"$work/mesh/.cargo/skippy-local.toml"
printf '#!/bin/sh\necho "local checkout"\n' >"$work/mesh/scripts/skippy-source.sh"
printf '#!/bin/sh\necho MINGW64_NT\n' >"$work/bin/uname"
cat >"$work/bin/cygpath" <<'EOF'
#!/bin/sh
echo "$2"
EOF
cat >"$work/bin/git" <<'EOF'
#!/bin/sh
[ "$3" = rev-parse ] || exit 1
echo deadbeef
EOF
cat >"$work/bin/powershell" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$LLAMA_PATCH_DIR" >"$RUNNER_TEMP/selected"
diff -r llama_cpp/patches "$LLAMA_PATCH_DIR"
mkdir -p dist/native-runtimes
exit "${FAKE_EXIT:-0}"
EOF
chmod +x "$work/bin/"*
export RUNNER_TEMP="$work/temp dir"
unset LLAMA_PATCH_DIR
build="$work/mesh/scripts/build-skippy-runtime.sh"
"$build" --backend cpu >/dev/null
selected="$(cat "$RUNNER_TEMP/selected")"
[[ "$selected" == "$RUNNER_TEMP"/p.* && ! -e "$selected" ]]
rm "$RUNNER_TEMP/selected"
if FAKE_EXIT=1 "$build" --backend cpu >/dev/null; then exit 1; fi
selected="$(cat "$RUNNER_TEMP/selected")"
[[ "$selected" == "$RUNNER_TEMP"/p.* && ! -e "$selected" ]]
LLAMA_PATCH_DIR="$checkout/llama_cpp/patches" "$build" --backend cpu >/dev/null
[[ "$(cat "$RUNNER_TEMP/selected")" == "$checkout/llama_cpp/patches" ]]
echo 'skippy Windows patch staging: ok'
