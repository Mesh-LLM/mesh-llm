'use strict'

const path = require('node:path')
const fs = require('node:fs')
const nativeRuntime = require('./native-runtime')
const { Inference, OpenAIRequestError } = require('./inference')
const { LiveTranscription, startLiveTranscription } = require('./live-transcription')
const { Models } = require('./models')
const { Memberships } = require('./memberships')
const { TaskError, runTask } = require('./tasks')
const nativeModuleCache = new Map()

function loadNativeAddon() {
  const explicit = process.env.MESHLLM_NODE_NATIVE_PATH
  if (explicit) return loadNativeFile(explicit)

  const platformArch = `${process.platform}-${process.arch}`
  const candidates = [
    path.join(__dirname, 'native', platformArch, 'mesh_llm_nodejs.node'),
    path.join(__dirname, 'native', 'mesh_llm_nodejs.node')
  ]

  const repoRoot = path.resolve(__dirname, '..', '..', '..')
  const sourceDirectory = path.join(repoRoot, 'mesh', 'sdk', 'node')
  if (path.relative(sourceDirectory, __dirname) === '' &&
      fs.existsSync(path.join(repoRoot, 'mesh', 'crates', 'mesh-llm-nodejs', 'Cargo.toml'))) {
    const targetRoot = path.resolve(repoRoot, process.env.CARGO_TARGET_DIR || 'target')
    candidates.push(
      path.join(targetRoot, 'release', nativeAddonName()),
      path.join(targetRoot, 'debug', nativeAddonName())
    )
  }

  const errors = []
  for (const candidate of candidates) {
    try {
      return loadNativeFile(candidate)
    } catch (error) {
      if (error && error.code !== 'MODULE_NOT_FOUND') errors.push(`${candidate}: ${error.message}`)
    }
  }

  throw new Error(
    `MeshLLM Node native addon was not found for ${platformArch}. ` +
    `Run npm run build:native, install a package with prebuilt native assets, ` +
    `or set MESHLLM_NODE_NATIVE_PATH. ${errors.join('; ')}`
  )
}

function loadNativeFile(file) {
  const resolved = path.resolve(file)
  const cached = nativeModuleCache.get(resolved)
  if (cached) return cached
  const mod = { exports: {} }
  // process.dlopen lets development builds load the platform library directly
  // from target/{debug,release}; cache the exports so repeated SDK imports do
  // not initialize the native addon more than once for the same resolved path.
  process.dlopen(mod, resolved)
  nativeModuleCache.set(resolved, mod.exports)
  return mod.exports
}

function nativeAddonName() {
  if (process.platform === 'win32') return 'mesh_llm_nodejs.dll'
  if (process.platform === 'darwin') return 'libmesh_llm_nodejs.dylib'
  return 'libmesh_llm_nodejs.so'
}

const native = loadNativeAddon()
nativeRuntime.configureNativeRuntimeBinding(native)

class Node {
  constructor(handle) {
    this._handle = handle
    this.inference = new Inference(handle)
    this.models = new Models(handle)
    this._memberships = new Memberships(handle)
  }

  static create(options = {}) {
    const handle = native.Node.create(
      options.mode || 'client',
      options.joinTokens || [],
      options.models || [],
      options.autoJoin === true,
      options.ownerKeyPath || null,
      options.apiPort ?? 9337,
      options.consolePort ?? 3131
    )
    return new Node(handle)
  }

  /** Pass the complete Rust embedded-node configuration to the native core. */
  static fromConfig(config = {}) {
    return new Node(native.Node.createConfig(JSON.stringify(config)))
  }

  start() {
    return this._handle.start()
  }

  stop() {
    return this._handle.stop()
  }

  async status() {
    return parse(await this._handle.statusJson())
  }

  /** Fresh local observation; null means unavailable or incomplete. */
  async runtimeCapacity(model) {
    return await this._handle.runtimeCapacity(model) ?? null
  }

  async runtimeMetrics(model) {
    return await this._handle.runtimeMetrics(model)
  }

  joinToken(token) {
    return this._handle.joinToken(token)
  }

  startLiveTranscription(options = {}) {
    return startLiveTranscription(this._handle, options)
  }

  runTask(model, request, options) {
    return runTask(this._handle, () => native.TaskCancellation.create(), model, request, options)
  }

  addMembership(config) { return this._memberships.add(config) }

  removeMembership(name) { return this._memberships.remove(name) }

  memberships() { return this._memberships.list() }
}

function parse(json) {
  return JSON.parse(json)
}

module.exports = {
  LiveTranscription,
  Inference,
  Models,
  Node,
  OpenAIRequestError,
  TaskError,
  currentMeshVersion: nativeRuntime.currentMeshVersion,
  currentSkippyAbiVersion: nativeRuntime.currentSkippyAbiVersion,
  installNativeRuntime: nativeRuntime.installNativeRuntime,
  installedNativeRuntimes: nativeRuntime.installedNativeRuntimes,
  removeNativeRuntime: nativeRuntime.removeNativeRuntime,
  pruneNativeRuntimes: nativeRuntime.pruneNativeRuntimes,
  resolveNativeRuntime: nativeRuntime.resolveNativeRuntime,
  validateNativeRuntime: nativeRuntime.validateNativeRuntime
}
