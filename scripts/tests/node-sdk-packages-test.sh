#!/usr/bin/env bash
# Exercise staging with real npm tarballs and tiny stand-ins for the native bindings.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export HOME="$work/home" npm_config_offline=true
mkdir -p "$HOME" "$work/scripts" "$work/mesh/sdk/node" "$work/target/node-sdk-client"
cp "$root/scripts/check-node-sdk-packages.sh" "$work/scripts/"
cd "$work"
printf '{"name":"@mesh-llm/sdk","version":"1.2.3"}\n' > mesh/sdk/node/package.json
echo "exports.currentMeshVersion = () => '1.2.3'" > mesh/sdk/node/index.js
client=target/node-sdk-client
target=$(node -p "process.platform + '-' + process.arch")
printf '{"name":"@mesh-llm/sdk-client","version":"1.2.3","os":["%s"],"cpu":["%s"],"exports":{".":{"types":"./index.d.ts","default":"./index.js"}}}\n' \
    "${target%-*}" "${target#*-}" > "$client/package.json"
echo 'export declare class Node {}' > "$client/index.d.ts"
cat > "$client/index.js" <<'JS'
exports.Node = { create: () => ({
  start() {}, stop() {}, status() { return { running: true, mode: 'client' } }
}) }
exports.Inference = exports.Models = exports.OpenAIRequestError = class {}
JS
bash scripts/check-node-sdk-packages.sh dist
archive="dist/mesh-llm-sdk-client-1.2.3-$target.tgz"
test -s "$archive"
tar -xOf "$archive" package/index.js | cmp - "$client/index.js"
echo 'throw new Error("broken client")' > "$client/index.js"
if bash scripts/check-node-sdk-packages.sh broken >log 2>&1; then
    echo 'a failed import must prevent release staging' >&2
    exit 1
fi
grep -q 'broken client' log
test ! -e broken
