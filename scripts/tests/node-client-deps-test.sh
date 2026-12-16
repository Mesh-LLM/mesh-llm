#!/usr/bin/env bash
# Exercise the same Cargo override and rejection path used by packagers.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
export CARGO="$work/cargo fixture" TREE="$work/tree"
cat > "$CARGO" <<'CARGO'
#!/usr/bin/env bash
set -eu
[[ "$1" == tree ]]
cat "$TREE"
CARGO
chmod +x "$CARGO"
check=(node "$root/mesh/sdk/node/scripts/check-client-deps.mjs")
printf '%s\n' 'mesh-llm-client v1.0.0' 'skippy-model-ref v1.0.0' > "$TREE"
"${check[@]}"
for dependency in mesh-llm-host-runtime mesh-llm-ui skippy-inference-api ggml-sys; do
    printf '%s v1.0.0\n' "$dependency" > "$TREE"
    if "${check[@]}" > "$work/error" 2>&1; then
        echo "accepted forbidden dependency $dependency" >&2
        exit 1
    fi
    grep -Fq "Client build includes serving dependencies: $dependency" "$work/error"
done

# Inspect the actual build flags without compiling or replacing any local addon.
cat > "$CARGO" <<'CARGO'
#!/usr/bin/env bash
set -eu
[[ "$1" == build ]]
while [[ "$1" != --features ]]; do shift; done
printf '%s\n' "$2" > "$TREE"
exit 42
CARGO
check_features() {
    local onnx="$1" expected="$2"
    shift 2
    if MESH_NODE_ONNX_TASK_RUNTIME="$onnx" node "$root/mesh/sdk/node/scripts/build-native.mjs" "$@"; then
        exit 1
    else
        [[ $? == 42 ]]
    fi
    grep -Fxq "$expected" "$TREE"
}
check_features 0 embedded-runtime
check_features 1 embedded-runtime,onnx-task-runtime
check_features 1 client-only --client-only
