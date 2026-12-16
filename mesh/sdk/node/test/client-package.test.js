'use strict'

const assert = require('node:assert/strict')
const { execFileSync, spawnSync } = require('node:child_process')
const { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } = require('node:fs')
const { tmpdir } = require('node:os')
const { join } = require('node:path')
const test = require('node:test')

test('repacking for another target ships one addon and rejects other platforms', async t => {
  const { stageClientPackage } = await import('../scripts/stage-client-package.mjs')
  const dir = mkdtempSync(join(tmpdir(), 'mesh-sdk-pack-'))
  t.after(() => rmSync(dir, { recursive: true, force: true }))
  const stage = join(dir, 'package')
  const source = join(dir, 'fixture.node')
  writeFileSync(source, 'packaging fixture')
  stageClientPackage(stage, source, process.platform, process.arch)
  const otherOS = process.platform === 'linux' ? 'darwin' : 'linux'
  const otherCPU = process.arch === 'x64' ? 'arm64' : 'x64'
  const npm = process.env.npm_execpath
  for (const [os, cpu] of [[otherOS, process.arch], [process.platform, otherCPU]]) {
    const target = `${os}-${cpu}`
    stageClientPackage(stage, source, os, cpu)
    assert.deepEqual(readdirSync(join(stage, 'native')), [target])
    const consumer = join(dir, target)
    mkdirSync(consumer)
    writeFileSync(join(consumer, 'package.json'), '{"private":true}')
    const opts = { cwd: consumer, encoding: 'utf8' }
    const [pack] = JSON.parse(execFileSync(process.execPath, [npm, 'pack', stage, '--json'], opts))
    assert.ok(pack.files.some(file => file.path === 'example/client.cjs'))
    assert.deepEqual(pack.files.filter(f => f.path.endsWith('.node')).map(f => f.path),
      [`native/${target}/mesh_llm_nodejs.node`])
    const result = spawnSync(process.execPath, [npm, 'install', '--offline', '--ignore-scripts',
      '--no-audit', '--no-fund', join(consumer, pack.filename)], opts)
    assert.notEqual(result.status, 0, target)
    assert.match(result.stderr, /EBADPLATFORM/, target)
  }
})
