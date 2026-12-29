[unix]
bootstrap-build-tools:
    @scripts/bootstrap-build-tools

[windows]
bootstrap-build-tools:
    @powershell -NoProfile -ExecutionPolicy Bypass -File scripts/bootstrap-build-tools.ps1

[private]
[unix]
with-lld *COMMAND:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -n "${CARGO_BUILD_RUSTC_WRAPPER:-}" ]]; then
        command -v "$CARGO_BUILD_RUSTC_WRAPPER" >/dev/null 2>&1 || {
            echo "Error: $CARGO_BUILD_RUSTC_WRAPPER is required; install it and retry." >&2
            exit 1
        }
    elif command -v sccache >/dev/null 2>&1; then
        :
    elif command -v kache >/dev/null 2>&1; then
        export CARGO_BUILD_RUSTC_WRAPPER=kache
    else
        echo "Error: sccache or kache is required; install one and retry." >&2
        exit 1
    fi
    scripts/cargo-linker --mesh-probe >/dev/null
    exec {{ COMMAND }}

[private]
[windows]
[script("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File")]
@with-lld *COMMAND:
    $ErrorActionPreference = 'Stop'
    # Look for sccache.exe on PATH directly: Get-Command, on a name it cannot
    # find, first rebuilds the module analysis cache, which takes seconds on a
    # fresh runner. A malformed PATH entry is skipped.
    $sccache = $env:PATH -split ';' | Where-Object { $_ } | Where-Object { Test-Path -LiteralPath "$_\sccache.exe" -PathType Leaf -ErrorAction SilentlyContinue }
    if (-not $sccache) { throw 'sccache is required; install it and retry.' }
    $LASTEXITCODE = 0
    Invoke-Expression '{{ COMMAND }}'
    exit $LASTEXITCODE


# Build everything needed to run a model: the Skippy runtime, then the MeshLLM
# host and console. The host finds the runtime beside it. The runtime is built
# from source at the Skippy commit pinned in Cargo.lock; it is downloaded from
# Skippy's release instead when that commit is a published release with a
# package for this machine and backend. Another Skippy source is selected with
# scripts/skippy-source.sh, and MESH_LLM_RUNTIME_FROM_SOURCE=1 forces a source
# build.
#   just build                               backend detected for this machine
#   just build backend=cpu
#   just build backend=cuda cuda_arch='120;86'
#   just build backend=rocm rocm_arch='gfx942;gfx90a'
#   just build backend=vulkan
# `just mesh` builds the host alone. Windows needs Git Bash for the runtime.
[unix]
build backend="" cuda_arch="" rocm_arch="": (runtime "debug" backend cuda_arch rocm_arch)
    @scripts/build-host.sh --profile debug

# Fast local iteration build.
[unix]
build-dev backend="" cuda_arch="" rocm_arch="": (runtime "dev" backend cuda_arch rocm_arch)
    @scripts/build-host.sh --profile dev

# Fast dev/verification build with the synthetic inference runtime and virtual
# hardware personas enabled. Skips building a native Skippy runtime; pass
# `ui="1"` to also rebuild the embedded React console. Never used for releases.
[unix]
build-sim ui="0":
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ "{{ ui }}" == "1" ]]; then
        scripts/build-ui.sh mesh/crates/mesh-llm-ui
    fi
    just with-lld cargo build -p mesh-llm --features synthetic-runtime

# Launch a hermetic synthetic multi-node cluster for local agent verification.
[unix]
[positional-arguments]
sim-cluster *ARGS:
    @python3 scripts/sim-cluster.py "$@"

[windows]
build backend="" cuda_arch="" rocm_arch="":
    @powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-windows.ps1 -BuildRuntime -Backend "{{ backend }}" -CudaArch "{{ cuda_arch }}" -RocmArch "{{ rocm_arch }}"

# Fast local iteration build.
[windows]
build-dev backend="" cuda_arch="" rocm_arch="":
    @powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-windows.ps1 -BuildProfile dev -BuildRuntime -Backend "{{ backend }}" -CudaArch "{{ cuda_arch }}" -RocmArch "{{ rocm_arch }}"

# Download or build only the Skippy runtime beside the host for this profile.
[unix]
runtime profile="debug" backend="" cuda_arch="" rocm_arch="":
    @bash scripts/build-skippy-runtime.sh --profile "{{ profile }}" --backend "{{ backend }}" --cuda-arch "{{ cuda_arch }}" --rocm-arch "{{ rocm_arch }}"

[windows]
runtime profile="debug" backend="" cuda_arch="" rocm_arch="":
    @powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build-windows.ps1 -RuntimeOnly -BuildProfile "{{ profile }}" -Backend "{{ backend }}" -CudaArch "{{ cuda_arch }}" -RocmArch "{{ rocm_arch }}"

# Build the installable host-private OpenAI lifecycle observer exemplar.
build-openai-exchange-exemplar message_format="human":
    @just with-lld cargo build -p mesh-llm-plugin --example openai-exchange-observer --message-format={{ message_format }}

# Produce a local-install archive, with the same plugin.toml/executable layout as releases.
[unix]
package-openai-exchange-exemplar:
    #!/usr/bin/env bash
    set -euo pipefail
    package_root="$(mktemp -d)"
    trap 'rm -rf "$package_root"' EXIT
    plugin_name=openai-exchange-observer
    just build-openai-exchange-exemplar json > "$package_root/build.json"
    # Cargo reports the artifact built by this invocation, including configured
    # target directories and build target triples. Never fall back to a stale binary.
    plugin_executable="$(jq -er -s 'map(select(.reason == "compiler-artifact" and .target.name == "openai-exchange-observer" and .executable != null)) | last | .executable // error("exemplar executable missing from Cargo artifacts")' "$package_root/build.json")"
    mkdir -p "$package_root/$plugin_name" dist
    cp "$plugin_executable" "$package_root/$plugin_name/$plugin_name"
    printf 'name = "%s"\nversion = "1.0.0"\n' "$plugin_name" > "$package_root/$plugin_name/plugin.toml"
    "$plugin_executable" --manifest > "$package_root/$plugin_name/plugin-manifest.json"
    tar -czf "dist/$plugin_name.tar.gz" -C "$package_root" "$plugin_name"

# Run installed-process lifecycle conformance over loopback HTTP and QUIC.
[unix]
test-openai-exchange-conformance: package-openai-exchange-exemplar
    @just with-lld cargo test -p mesh-llm-plugin --example openai-exchange-observer
    @just with-lld cargo test -p mesh-llm-host-runtime --lib --no-default-features installed_ -- --ignored --test-threads=1

# Run an ignored perf or A/B test with -O3, lto=false, parallel CGUs, and kache (falling back to sccache).
[unix]
[positional-arguments]
perf-test package test_name *args:
    #!/usr/bin/env bash
    set -euo pipefail
    package="$1"
    test_name="$2"
    shift 2
    scripts/prepare-ort-build-dirs.sh release-fast
    if [[ -z "${CARGO_BUILD_RUSTC_WRAPPER:-}" ]]; then
        if command -v kache >/dev/null 2>&1; then
            export CARGO_BUILD_RUSTC_WRAPPER=kache
        elif command -v sccache >/dev/null 2>&1; then
            export CARGO_BUILD_RUSTC_WRAPPER=sccache
        fi
    fi
    extra_cargo_args=()
    if [[ "$package" == "mesh-llm-host-runtime" && "$test_name" == "local_stream_perf_ab" ]]; then
        extra_cargo_args+=(--features bench-support)
    fi
    if [[ -f "mesh/crates/$package/tests/$test_name.rs" || -f "mesh/crates/$package/tests/$test_name/main.rs" ]]; then
        exec just with-lld cargo test --profile release-fast -p "$package" "${extra_cargo_args[@]}" --test "$test_name" -- --ignored --nocapture "$@"
    fi
    list_out="$(just with-lld cargo test --profile release-fast -p "$package" "${extra_cargo_args[@]}" --lib "$test_name" -- --ignored --list "$@")"
    matched="$(printf '%s\n' "$list_out" | grep -c ': test$' || true)"
    if [[ "$matched" -eq 0 ]]; then
        echo "Error: no ignored test matched '$test_name' in package '$package'" >&2
        exit 1
    fi
    exec just with-lld cargo test --profile release-fast -p "$package" "${extra_cargo_args[@]}" --lib "$test_name" -- --ignored --nocapture "$@"
