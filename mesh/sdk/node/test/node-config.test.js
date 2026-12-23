'use strict'

const assert = require('node:assert/strict')
const test = require('node:test')

test('Node.fromConfig forwards the full in-memory config to the native SDK', async t => {
  const configs = []
  const legacyArgs = []
  const nativeHandle = {
    statusJson: async () => '{"running":false,"mode":"serve"}'
  }

  t.mock.method(process, 'dlopen', mod => {
    mod.exports = {
      Node: {
        createConfig(json) {
          configs.push(JSON.parse(json))
          return nativeHandle
        },
        create(...args) {
          legacyArgs.push(args)
          return nativeHandle
        }
      }
    }
  })

  const { Node } = require('..')
  const config = {
    mode: 'serve_only',
    http: { api_port: 9347 },
    admission: { owner_required: true },
    mesh: {
      runtime: { kv_cache: { disk: { mode: 'fixed', budget_mib: 16384 } } },
      models: [{ model: 'publisher/model:quant', throughput: { parallel: 2 } }],
      plugin: [{
        name: 'example',
        enabled: true,
        settings: { upstreams: [{ url: 'http://127.0.0.1:8000/v1', enabled: true }] }
      }]
    },
    storage: { state_dir: '/app/state' }
  }

  const node = Node.fromConfig(config)
  assert.ok(node instanceof Node)
  assert.deepEqual(await node.status(), { running: false, mode: 'serve' })
  Node.fromConfig()
  assert.deepEqual(configs, [config, {}])

  Node.create({ mode: 'serve', models: ['publisher/model:quant'] })
  assert.deepEqual(legacyArgs, [['serve', [], ['publisher/model:quant'], false, null, 9337, 3131]])
})
