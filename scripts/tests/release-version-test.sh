#!/usr/bin/env bash
# Exercise a version bump on the tracked release inputs without resolving dependencies.
set -euo pipefail

cd "$(dirname "$0")/../.."
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git ls-files -z Cargo.toml 'mesh/crates/*/Cargo.toml' 'mesh/crates/*/README.md' \
    mesh/crates/mesh-llm-ui/package.json mesh/crates/mesh-llm-ui/pnpm-lock.yaml \
    'mesh/crates/mesh-llm-config/src/model/built_in_schema/*.rs' \
    mesh/crates/mesh-llm-host-runtime/tests/fixtures/config_schema_reference.json \
    'mesh/docs/*.md' mesh/docs/plugins/exemplars/web-ui/Cargo.lock 'mesh/docs-site/content/*.mdx' \
    'mesh/sdk/*.md' 'mesh/sdk/*.kts' mesh/sdk/node/package.json \
    mesh/sdk/swift/scripts/generate-swift-bindings.sh scripts/release-version.sh |
    tar -cf - --null -T - | tar -xf - -C "$work"
ui=mesh/crates/mesh-llm-ui
cd "$work"
git init -q
git add -f mesh/crates/*/Cargo.toml
cat >cargo <<'EOF'
#!/bin/sh
[ "$1" = metadata ]
EOF
chmod +x cargo
cp "$ui/pnpm-lock.yaml" original-lock
PATH="$work:$PATH" scripts/release-version.sh v9.8.7-rc.1 >/dev/null
for manifest in "$ui/package.json" mesh/sdk/node/package.json; do
    jq -e '.version == "9.8.7-rc.1"' "$manifest" >/dev/null
done
cmp original-lock "$ui/pnpm-lock.yaml"
echo 'Release package versions: ok'
