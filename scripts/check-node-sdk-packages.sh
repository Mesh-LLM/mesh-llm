#!/usr/bin/env bash
# Exercise both tarballs as an npm consumer. An optional directory retains the tested client.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
version=$(node -p "require('./mesh/sdk/node/package.json').version")
smoke=$(mktemp -d)
trap 'rm -rf "$smoke"' EXIT
mkdir -p "$smoke/tarballs" "$smoke/consumer"
for package in "$root/mesh/sdk/node" "$root/target/node-sdk-client"; do
    (cd "$package" && npm pack --pack-destination "$smoke/tarballs" >/dev/null)
done
cd "$smoke/consumer"
echo '{}' > package.json
npm install --offline --no-audit --no-fund "$smoke/tarballs/"*.tgz
node --input-type=module - "$version" <<'JS'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import embedded from '@mesh-llm/sdk'
import client from '@mesh-llm/sdk-client'
assert.equal(embedded.currentMeshVersion(), process.argv[2])
assert.deepEqual(Object.keys(client).sort(), ['Inference', 'Models', 'Node', 'OpenAIRequestError'])
const manifest = JSON.parse(readFileSync('node_modules/@mesh-llm/sdk-client/package.json'))
assert.equal(manifest.version, process.argv[2])
assert.deepEqual(manifest.os, [process.platform])
assert.deepEqual(manifest.cpu, [process.arch])
const types = readFileSync('node_modules/@mesh-llm/sdk-client/' + manifest.exports['.'].types, 'utf8')
assert.match(types, /export declare class Node/)
const node = client.Node.create()
try {
  await node.start()
  assert.deepEqual(await node.status(), { running: true, mode: 'client' })
} finally {
  await node.stop()
}
JS
if [[ $# -gt 0 ]]; then
    cd "$root"
    target=$(node -p "process.platform + '-' + process.arch")
    mkdir -p "$1"
    cp "$smoke/tarballs/mesh-llm-sdk-client-$version.tgz" "$1/mesh-llm-sdk-client-$version-$target.tgz"
fi
