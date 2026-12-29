'use strict'

const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const test = require('node:test')
const vm = require('node:vm')

const directory = path.resolve(__dirname, '..')

function load(available, options = {}) {
  const attempted = []
  const module = { exports: {} }
  const evaluate = () => vm.runInNewContext(fs.readFileSync(path.join(directory, 'index.js'), 'utf8'), {
    module, exports: module.exports, __dirname: options.directory || directory,
    require: id => id.startsWith('.') ? require(path.resolve(directory, id)) : require(id),
    process: {
      env: options.env || {}, platform: options.platform || 'linux', arch: 'x64',
      dlopen(target, file) {
        attempted.push(file)
        if (file !== available) {
          const error = new Error('fixture has no addon at this path')
          error.code = 'MODULE_NOT_FOUND'
          throw error
        }
        target.exports = { currentMeshVersion: () => 'fixture' }
      }
    }
  })
  if (options.missing) {
    assert.throws(evaluate, /native addon was not found/)
  } else {
    evaluate()
    assert.equal(module.exports.currentMeshVersion(), 'fixture')
  }
  return attempted
}

test('development addons are found under the workspace target directory', () => {
  const root = path.resolve(directory, '../../..')
  assert.ok(fs.existsSync(path.join(root, 'Cargo.lock')))
  for (const [platform, filename] of [
    ['linux', 'libmesh_llm_nodejs.so'],
    ['darwin', 'libmesh_llm_nodejs.dylib'],
    ['win32', 'mesh_llm_nodejs.dll']
  ]) {
    for (const profile of ['release', 'debug']) {
      const available = path.join(root, 'target', profile, filename)
      const attempted = load(available, { platform })
      assert.equal(attempted.at(-1), available)
    }
  }
})

test('bundled and explicit addons retain precedence over development builds', () => {
  const bundled = path.join(directory, 'native', 'linux-x64', 'mesh_llm_nodejs.node')
  assert.deepEqual(load(bundled), [bundled])
  const flat = path.join(directory, 'native', 'mesh_llm_nodejs.node')
  assert.deepEqual(load(flat), [bundled, flat])
  const explicit = path.resolve(directory, 'fixture.node')
  assert.deepEqual(load(explicit, { env: { MESHLLM_NODE_NATIVE_PATH: explicit } }), [explicit])
})

// No addon is loaded: dlopen is a VM stub that records candidate paths.
test('npm-layout installs never probe the application target directory', t => {
  const app = fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'mesh-sdk-consumer-'))
  t.after(() => fs.rmSync(app, { recursive: true, force: true }))
  const installed = path.join(app, 'node_modules', '@mesh-llm', 'sdk')
  const attempted = load(undefined, { directory: installed, missing: true })
  assert.deepEqual(attempted, [
    path.join(installed, 'native', 'linux-x64', 'mesh_llm_nodejs.node'),
    path.join(installed, 'native', 'mesh_llm_nodejs.node')
  ])
})

test('an npm install inside the Mesh workspace ignores its Cargo output', () => {
  const root = path.resolve(directory, '../../..')
  const installed = path.join(root, 'node_modules', '@mesh-llm', 'sdk')
  const bundled = path.join(installed, 'native', 'linux-x64', 'mesh_llm_nodejs.node')
  const explicit = path.join(root, 'custom.node')
  assert.deepEqual(load(undefined, { directory: installed, missing: true }), [
    bundled, path.join(installed, 'native', 'mesh_llm_nodejs.node')
  ])
  assert.deepEqual(load(bundled, { directory: installed }), [bundled])
  assert.deepEqual(load(explicit, {
    directory: installed, env: { MESHLLM_NODE_NATIVE_PATH: explicit }
  }), [explicit])
})

test('only source imports follow the same Cargo target override as build:native', () => {
  const root = path.resolve(directory, '../../..')
  const installed = path.join(root, 'node_modules', '@mesh-llm', 'sdk')
  for (const target of ['custom', path.join(root, 'elsewhere', 'build')]) {
    const env = { CARGO_TARGET_DIR: target }
    const targetRoot = path.resolve(root, target)
    const debug = path.join(targetRoot, 'debug', 'libmesh_llm_nodejs.so')
    assert.deepEqual(load(debug, { env }).slice(2), [
      path.join(targetRoot, 'release', 'libmesh_llm_nodejs.so'), debug
    ])
    assert.equal(load(debug, { directory: installed, env, missing: true }).length, 2)
  }
})
