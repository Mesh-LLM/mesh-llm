#!/usr/bin/env bash
# Build the backend-neutral MeshLLM host. Native code belongs in a separately
# packaged runtime; this script must never prepare or link a llama.cpp backend.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../scripts" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/macos-deployment-target.sh"
UI_DIR="$REPO_ROOT/mesh/crates/mesh-llm-ui"
BUILD_PROFILE="${MESH_LLM_BUILD_PROFILE:-debug}"

usage() {
    echo "usage: scripts/build-host.sh [--profile debug|dev|release]" >&2
}

while (($# > 0)); do
    case "$1" in
        --profile)
            BUILD_PROFILE="${2:-}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            exit 1
            ;;
    esac
done

case "$BUILD_PROFILE" in
    debug|dev|release) ;;
    *)
        echo "unsupported host build profile: $BUILD_PROFILE" >&2
        exit 1
        ;;
esac

stamp_build_version() {
    local release_version=""
    local pkgid=""
    local sha=""
    local dirty_suffix=""

    if [[ -n "${MESH_LLM_BUILD_VERSION:-}" ]]; then
        echo "Using preset MESH_LLM_BUILD_VERSION: $MESH_LLM_BUILD_VERSION"
        return 0
    fi

    if ! pkgid="$(cd "$REPO_ROOT" && cargo pkgid -p mesh-llm 2>/dev/null)"; then
        echo "Warning: unable to derive build version; cargo pkgid unavailable." >&2
        unset MESH_LLM_BUILD_VERSION || true
        return 0
    fi
    release_version="${pkgid##*#}"
    if [[ -z "$release_version" || "$release_version" == "$pkgid" ]]; then
        echo "Warning: unable to derive build version; cargo pkgid output was unexpected." >&2
        unset MESH_LLM_BUILD_VERSION || true
        return 0
    fi

    # A release product reports the plain workspace version. Non-release builds
    # append the commit SHA so `mesh-llm --version` cannot be mistaken for a
    # release binary, and so is_sha_build() resolves native runtimes from the
    # latest release rather than a pinned tag. This mirrors build-windows.ps1.
    if [[ "$BUILD_PROFILE" == "release" ]]; then
        export MESH_LLM_BUILD_VERSION="$release_version"
        echo "Using release MESH_LLM_BUILD_VERSION: $MESH_LLM_BUILD_VERSION"
        return 0
    fi

    if ! sha="$(git -C "$REPO_ROOT" rev-parse --short=6 HEAD 2>/dev/null)" || [[ -z "$sha" ]]; then
        echo "Warning: unable to derive build version; git SHA unavailable." >&2
        unset MESH_LLM_BUILD_VERSION || true
        return 0
    fi
    sha="$(printf '%s' "$sha" | tr '[:lower:]' '[:upper:]')"

    local status_output=""
    if ! status_output="$(git -C "$REPO_ROOT" status --porcelain --untracked-files=all 2>/dev/null)"; then
        echo "Warning: unable to derive build version; git status unavailable." >&2
        unset MESH_LLM_BUILD_VERSION || true
        return 0
    fi
    if [[ -n "$status_output" ]]; then
        dirty_suffix=".dirty"
    fi

    export MESH_LLM_BUILD_VERSION="${release_version}+g${sha}${dirty_suffix}"
    echo "Derived MESH_LLM_BUILD_VERSION: $MESH_LLM_BUILD_VERSION"
}

if [[ "${MESH_LLM_DYNAMIC_NATIVE_RUNTIME:-1}" != "1" ]]; then
    echo "Host builds must use dynamic native runtimes; MESH_LLM_DYNAMIC_NATIVE_RUNTIME=0 is unsupported." >&2
    exit 1
fi

report_analytics_key() {
    # Report presence only. The key itself must never reach build logs.
    if [[ -n "${MESH_LLM_POSTHOG_KEY:-}" ]]; then
        echo "Built-in analytics key present: releases from this build report anonymous usage."
    else
        echo "No built-in analytics key: this build reports nothing unless MESH_LLM_POSTHOG_KEY is set at runtime."
    fi
    if [[ -n "${SKIPPY_POSTHOG_KEY:-}" ]]; then
        echo "Built-in Skippy analytics key present: engine events go to Skippy's project when mesh-llm reporting is on."
    else
        echo "No built-in Skippy analytics key: engine events are not reported unless SKIPPY_POSTHOG_KEY is set at runtime."
    fi
}

report_analytics_key

echo "Building backend-neutral MeshLLM host (profile: $BUILD_PROFILE)."
if [[ "${MESH_LLM_SKIP_UI:-0}" != "1" ]]; then
    MESH_LLM_BUILD_PROFILE="$BUILD_PROFILE" "$SCRIPT_DIR/build-ui.sh" "$UI_DIR"
else
    echo "Skipping mesh-llm UI build because MESH_LLM_SKIP_UI=1."
fi

stamp_build_version

# `dev` and `debug` share `target/debug`, so ask for the directory, not the profile.
case "$BUILD_PROFILE" in
    release) ort_profile=release ;;
    *) ort_profile=debug ;;
esac
"$SCRIPT_DIR/prepare-ort-build-dirs.sh" "$ort_profile"

# `--no-default-features` drops `onnx-task-runtime`, so name it again: the
# shipped host serves ONNX task models from a local CPU or ANE runtime.
host_features="web-ui,dynamic-native-runtime,onnx-task-runtime"
# A local Skippy override (scripts/skippy-source.sh) changes the lockfile.
locked=(--locked)
[[ -f "$REPO_ROOT/.cargo/skippy-local.toml" ]] && locked=()
cargo_args=(build ${locked[@]+"${locked[@]}"} -p mesh-llm --bin mesh-llm --no-default-features \
    --features "$host_features")
if [[ "$BUILD_PROFILE" == "release" ]]; then
    cargo_args+=(--release)
fi
(cd "$REPO_ROOT" && cargo "${cargo_args[@]}")

if [[ "$BUILD_PROFILE" == "release" ]]; then
    echo "Mesh host: target/release/mesh-llm"
else
    echo "Mesh host: target/debug/mesh-llm"
fi
