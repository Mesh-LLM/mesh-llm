import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const sdkDir = fileURLToPath(new URL('../', import.meta.url))
const repoRoot = resolve(sdkDir, '../../..')

export function stageClientPackage(dest, source, platform, arch) {
  const binary = `native/${platform}-${arch}/mesh_llm_nodejs.node`
  rmSync(join(dest, 'native'), { recursive: true, force: true })
  mkdirSync(dirname(join(dest, binary)), { recursive: true })
  copyFileSync(source, join(dest, binary))
  mkdirSync(join(dest, 'client'), { recursive: true })
  const manifest = JSON.parse(readFileSync(join(sdkDir, 'package.json'), 'utf8'))
  const clientPackage = {
    name: '@mesh-llm/sdk-client', version: manifest.version, description: 'Native MeshLLM inference client',
    main: 'client/index.js', types: 'client/index.d.ts',
    exports: { '.': { types: './client/index.d.ts', default: './client/index.js' } },
    files: ['client/index.js', 'client/index.d.ts', 'index.d.ts', 'models.js', 'inference.js', binary, 'example/client.cjs', 'README.md', 'LICENSE*'],
    license: manifest.license, engines: manifest.engines, os: [platform], cpu: [arch]
  }
  writeFileSync(join(dest, 'package.json'), JSON.stringify(clientPackage, null, 2) + '\n')
  for (const file of ['index.d.ts', 'models.js', 'inference.js', 'client/index.d.ts', 'client/index.js']) {
    copyFileSync(join(sdkDir, file), join(dest, file))
  }
  mkdirSync(join(dest, 'example'), { recursive: true })
  copyFileSync(join(sdkDir, 'example', 'client.cjs'), join(dest, 'example', 'client.cjs'))
  copyFileSync(join(sdkDir, 'client', 'README.md'), join(dest, 'README.md'))
  copyFileSync(join(repoRoot, 'LICENSE'), join(dest, 'LICENSE'))
}
