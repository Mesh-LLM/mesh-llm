#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
builder="$root/scripts/build-skippy-runtime.sh"

bundle_dir() {
    local parent="$1" backend="$2" manifest selected=""
    for manifest in "$parent"/*/manifest.json; do
        [[ -f "$manifest" ]] || continue
        jq -e --arg backend "$backend" '.runtime.backend.kind == $backend' "$manifest" >/dev/null || continue
        if [[ -n "$selected" ]]; then
            echo "found multiple $backend runtime bundles under $parent" >&2
            return 1
        fi
        selected="${manifest%/manifest.json}"
    done
    if [[ -z "$selected" ]]; then
        echo "no $backend runtime bundle under $parent" >&2
        return 1
    fi
    printf '%s\n' "$selected"
}

case "${1:-}" in
    build)
        backend="$2"
        target="$3"
        args=(--profile release --backend "$backend" --from-source)
        output="$root/target/release/native-runtimes"
        if [[ "$target" == aarch64-pc-windows-msvc ]]; then
            args+=(--target "$target")
            output="$root/target/$target/release/native-runtimes"
        fi
        "$builder" "${args[@]}" >&2
        runtime="$(bundle_dir "$output" "$backend")"
        if [[ "${RUNNER_OS:-}" == Windows ]]; then
            runtime="$(cygpath -w "$runtime")"
        fi
        printf 'MESH_LLM_NATIVE_RUNTIME_DIR=%s\n' "$runtime"
        ;;
    smoke)
        python="$2"
        host="$3"
        model="$4"
        case "${RUNNER_OS:-}" in
            macOS)
                "$builder" --profile release --backend cpu --from-source
                runtime="$(bundle_dir "$root/target/release/native-runtimes" cpu)"
                args=(--runtime-dir "$runtime")
                ;;
            Windows)
                args=(--adjacent-runtime)
                ;;
            *)
                echo "release CPU host smoke requires RUNNER_OS=macOS or Windows" >&2
                exit 2
                ;;
        esac
        exec "$python" "$root/scripts/ci-cpu-host-smoke.py" "$host" "$model" "${args[@]}"
        ;;
    *)
        echo "usage: $0 build BACKEND TARGET | smoke PYTHON HOST MODEL" >&2
        exit 2
        ;;
esac
