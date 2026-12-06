import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const sdkDir = fileURLToPath(new URL('../', import.meta.url))
const repoRoot = resolve(sdkDir, '../../..')
const profile = process.env.MESH_NODE_PROFILE || 'release'
const triple = process.env.CARGO_BUILD_TARGET
const supportedTargets = {
  'aarch64-apple-darwin': ['darwin', 'arm64'],
  'aarch64-unknown-linux-gnu': ['linux', 'arm64'],
  'x86_64-unknown-linux-gnu': ['linux', 'x64'],
  'x86_64-pc-windows-msvc': ['win32', 'x64']
}
if (triple && !supportedTargets[triple]) throw new Error(`Unsupported Node addon target: ${triple}`)
const [platform, arch] = triple ? supportedTargets[triple] : [process.platform, process.arch]
const args = process.argv.slice(2)
if (args.length && (args.length !== 1 || args[0] !== '--client-only')) {
  throw new Error('Usage: node scripts/build-native.mjs [--client-only]')
}
const clientOnly = args.length === 1
const cargoArgs = ['build', '--locked', '-p', 'mesh-llm-nodejs', '--no-default-features',
  '--features', clientOnly ? 'client-only' : 'embedded-runtime']
if (profile === 'release') cargoArgs.push('--release')
if (profile === 'release' && platform === 'darwin') {
  // Avoid llvm-objcopy corrupting the LINKEDIT string pool in large Mach-O addons.
  cargoArgs.push('--config', 'profile.release.strip=false')
}

const build = spawnSync(process.env.CARGO || 'cargo', cargoArgs, {
  cwd: repoRoot,
  stdio: 'inherit',
  shell: process.platform === 'win32'
})
if (build.status !== 0) process.exit(build.status || 1)

const target = resolve(repoRoot, process.env.CARGO_TARGET_DIR || 'target')
const platformArch = `${platform}-${arch}`
const source = join(target, triple || '', profile, nativeLibraryName())
const packageDir = clientOnly ? stageClientPackage() : sdkDir
const destination = join(packageDir, 'native', platformArch)
mkdirSync(destination, { recursive: true })
copyFileSync(source, join(destination, 'mesh_llm_nodejs.node'))
console.log(`copied ${basename(source)} to ${destination}`)

function stageClientPackage() {
  const dest = join(repoRoot, 'target', 'node-sdk-client')
  mkdirSync(join(dest, 'client'), { recursive: true })
  const manifest = JSON.parse(readFileSync(join(sdkDir, 'package.json'), 'utf8'))
  const clientPackage = {
    name: '@mesh-llm/sdk-client', version: manifest.version, description: 'Native MeshLLM inference client',
    main: 'client/index.js', types: 'client/index.d.ts',
    exports: { '.': { types: './client/index.d.ts', default: './client/index.js' } },
    files: ['client/index.js', 'client/index.d.ts', 'index.d.ts', 'models.js', 'inference.js', 'native/', 'README.md', 'LICENSE*'],
    license: manifest.license, engines: manifest.engines, os: manifest.os, cpu: manifest.cpu
  }
  writeFileSync(join(dest, 'package.json'), JSON.stringify(clientPackage, null, 2) + '\n')
  for (const file of ['index.d.ts', 'models.js', 'inference.js', 'client/index.d.ts', 'client/index.js']) {
    copyFileSync(join(sdkDir, file), join(dest, file))
  }
  copyFileSync(join(sdkDir, 'client', 'README.md'), join(dest, 'README.md'))
  copyFileSync(join(repoRoot, 'LICENSE'), join(dest, 'LICENSE'))
  return dest
}

function nativeLibraryName() {
  if (platform === 'win32') return 'mesh_llm_nodejs.dll'
  if (platform === 'darwin') return 'libmesh_llm_nodejs.dylib'
  return 'libmesh_llm_nodejs.so'
}
