'use strict'

const assert = require('node:assert/strict')
const { execFileSync, spawnSync } = require('node:child_process')
const { mkdtempSync, readdirSync, rmSync, writeFileSync } = require('node:fs')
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
  stageClientPackage(stage, source, 'darwin', 'arm64')
  stageClientPackage(stage, source, 'linux', 'x64')
  assert.deepEqual(readdirSync(join(stage, 'native')), ['linux-x64'])
  const npm = process.env.npm_execpath
  const opts = { cwd: dir, encoding: 'utf8' }
  const [pack] = JSON.parse(execFileSync(process.execPath, [npm, 'pack', stage, '--json'], opts))
  assert.deepEqual(pack.files.filter(f => f.path.endsWith('.node')).map(f => f.path),
    ['native/linux-x64/mesh_llm_nodejs.node'])
  const archive = join(dir, pack.filename)
  for (const [os, cpu] of [['darwin', 'x64'], ['linux', 'arm64']]) {
    const result = spawnSync(process.execPath, [npm, 'install', '--offline', '--ignore-scripts',
      '--no-audit', '--no-fund', '--os', os, '--cpu', cpu, archive], opts)
    assert.notEqual(result.status, 0)
    assert.match(result.stderr, /EBADPLATFORM/)
  }
})
