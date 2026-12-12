import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../../..', import.meta.url))
const tree = execFileSync(process.env.CARGO || 'cargo', [
  'tree', '--locked', '-p', 'mesh-llm-nodejs', '--no-default-features', '--features', 'client-only',
  '--edges', 'normal,build', '--prefix', 'none', '--format', '{p}'
], { cwd: root, encoding: 'utf8' })
const packages = new Set(tree.split('\n').map(line => line.split(' ')[0]).filter(Boolean))
// These two crates contain model identities and artifact descriptions. Any additional
// Skippy dependency needs an explicit review of the client/serving boundary.
const modelTypes = new Set(['skippy-model-artifact', 'skippy-model-ref'])
const hostCrates = new Set(['mesh-llm-host-runtime', 'mesh-llm-embedded-runtime',
  'mesh-llm-ui', 'mesh-llm-console-server', 'mesh-llm-skippy-adapter', 'mesh-native-serving-plugin-host'])
const forbidden = [...packages].filter(name => hostCrates.has(name) ||
  (name.startsWith('skippy-') && !modelTypes.has(name)) || /^(ggml|llama-cpp)/.test(name))
if (forbidden.length) throw new Error(`Client build includes serving dependencies: ${forbidden.join(', ')}`)
console.log('Verified the client-only dependency boundary')
