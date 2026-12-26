import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { cpSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join } from 'node:path'

const root = mkdtempSync(join(tmpdir(), 'node-sdk-'))
try {
  // Run the SDK scripts in a disposable checkout. Node stands in for cargo:
  // its first argument ("tree" or "build") selects the fixture script.
  const scripts = join(root, 'mesh/sdk/node/scripts')
  cpSync(new URL('../../mesh/sdk/node/scripts', import.meta.url), scripts, { recursive: true })
  const bin = join(root, 'Cargo fixture')
  symlinkSync(dirname(process.execPath), bin, 'junction')
  const cargo = join(bin, basename(process.execPath))
  writeFileSync(join(root, 'tree'), 'console.log(process.env.TEST_TREE)')
  writeFileSync(join(root, 'build'), `
    console.log(process.argv[process.argv.indexOf('--features') + 1])
    process.exitCode = 42
  `)
  function run(script, env, ...args) {
    const result = spawnSync(process.execPath, [join(scripts, script), ...args], {
      encoding: 'utf8',
      env: { ...process.env, ...env, CARGO: cargo }
    })
    if (result.error) throw result.error
    return result
  }

  const check = tree => run('check-client-deps.mjs', { TEST_TREE: tree })
  const allowed = check('mesh-llm-client v1.0.0\nskippy-model-ref v1.0.0')
  assert.equal(allowed.status, 0, allowed.stderr)
  for (const dep of ['mesh-llm-host-runtime', 'mesh-llm-ui', 'skippy-inference-api', 'ggml-sys']) {
    const result = check(dep + ' v1.0.0')
    assert.notEqual(result.status, 0)
    assert.ok(result.stderr.includes('Client build includes serving dependencies: ' + dep), result.stderr)
  }

  function checkFeatures(onnx, expected, ...args) {
    const result = run('build-native.mjs', { MESH_NODE_ONNX_TASK_RUNTIME: onnx }, ...args)
    assert.equal(result.status, 42, result.stderr)
    assert.equal(result.stdout.trim(), expected)
  }
  checkFeatures('0', 'embedded-runtime')
  checkFeatures('1', 'embedded-runtime,onnx-task-runtime')
  checkFeatures('1', 'client-only', '--client-only')
} finally {
  rmSync(root, { recursive: true, force: true })
}
