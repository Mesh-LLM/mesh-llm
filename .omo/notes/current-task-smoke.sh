#!/usr/bin/env bash
# Parent-only GPU collection: RUNNER_E=... RUNNER_SHA256=... MANIFEST=... bash current-task-smoke.sh RT NEW_OUT
# Reads the archived commands.json beside MANIFEST and RT/inputs/short-eos-fixtures.
# Resolves answer IDs from the pinned tokenizer vocabulary. Never writes a QualityRow.
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: RUNNER_E=... RUNNER_SHA256=... MANIFEST=... bash current-task-smoke.sh RT NEW_OUT' >&2; exit 2; }
RT=$(realpath -e "$1"); DEST=$2
E=${RUNNER_E:?}; RUNNER_SHA256=${RUNNER_SHA256:?}; MANIFEST=${MANIFEST:?}
[[ $DEST == /* && $E == /* && $MANIFEST == /* && $RUNNER_SHA256 =~ ^[0-9a-f]{64}$ ]] || exit 2
E=$(realpath -e "$E"); MANIFEST=$(realpath -e "$MANIFEST")
PARENT=$(realpath -e "$(dirname "$DEST")"); OUT="$PARENT/$(basename "$DEST")"
EVIDENCE=$(realpath -e "$RT/evidence")
[[ $PARENT == "$EVIDENCE" || $PARENT == "$EVIDENCE/"* ]] || exit 2
[[ ! -e $OUT && ! -L $OUT ]] || { echo 'output already exists' >&2; exit 2; }
BUNDLE="$RT/attention-bundle-d712954489"; ADAPTER_DIR="$RT/final-ninfer-adapter"
X="$BUNDLE/xtask"; PTX="$BUNDLE/probes.ptx"; ADAPTER="$ADAPTER_DIR/ninfer_parity_adapter"
COMMANDS="$(dirname "$MANIFEST")/commands.json"; FIX="$RT/inputs/short-eos-fixtures"
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOKENIZER=/data/ai/models/src/Qwen3.8-27B/tokenizer.json
ENGINE=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/src/runtime/libninfer_engine.a
SCRIPT=$(realpath -e "$0")
for f in "$X" "$PTX" "$ADAPTER" "$BUNDLE/SHA256SUMS" "$ADAPTER_DIR/SHA256SUMS" "$BUNDLE/SOURCE_REVISION" "$COMMANDS" "$MANIFEST" "$E/run-qualification.sh" "$ART" "$TOKENIZER" "$ENGINE" "$ADAPTER_DIR/link.libs" "$FIX/manifest.json"; do
    [[ -s $f && -f $f ]] || { echo "missing $f" >&2; exit 2; }
done
runner_hash=$(sha256sum "$E/run-qualification.sh"); runner_hash=${runner_hash%% *}
[[ $runner_hash == "$RUNNER_SHA256" ]] || { echo 'runner digest mismatch' >&2; exit 2; }
# shellcheck source=/dev/null
source "$E/run-qualification.sh"
declare -F snapshot_environment >/dev/null
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -x -w 86400 9
[[ ! -e $OUT && ! -L $OUT ]] || exit 2
umask 077; mkdir "$OUT"
observed=0; inputs_ready=0
finish() {
    local rc=$? post=0
    trap - EXIT
    if [[ $observed == 1 ]]; then
        snapshot_environment after > "$OUT/snapshot-after.log" 2>&1 || post=1
        for k in services containers comfy; do cmp -s "$OUT/$k-before.txt" "$OUT/$k-after.txt" || post=1; done
        nvidia-smi -i 0 > "$OUT/device-after.txt" 2>&1 || post=1
    fi
    if [[ $inputs_ready == 1 ]]; then
        sha256sum -c "$OUT/inputs.sha256" > "$OUT/input-recheck.log" 2>&1 || post=1
        (cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-recheck.log" 2>&1 || post=1
        (cd "$ADAPTER_DIR" && sha256sum -c SHA256SUMS) > "$OUT/adapter-recheck.log" 2>&1 || post=1
    fi
    (( post == 0 )) || rc=2
    printf '%s\n' "$post" > "$OUT/postcheck.exit-code"
    printf '%s\n' "$rc" > "$OUT/runner.exit-code"
    python3 - "$OUT" <<'INVENTORY' || { rc=2; printf '%s\n' "$rc" > "$OUT/runner.exit-code"; }
import hashlib, pathlib, sys
root = pathlib.Path(sys.argv[1])
with (root / 'evidence.sha256').open('x') as out:
    for path in sorted(root.rglob('*')):
        if not path.is_file() or path.name == 'evidence.sha256' or path.relative_to(root).parts[0] in {'home', 'tmp', 'cuda-cache', 'cache'}: continue
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1048576), b''): h.update(block)
        out.write(f'{h.hexdigest()}  {path.relative_to(root)}\n')
INVENTORY
    exit "$rc"
}
trap finish EXIT
observed=1; snapshot_environment before > "$OUT/snapshot-before.log" 2>&1
nvidia-smi -i 0 > "$OUT/device-before.txt"
nvidia-smi -i 0 --query-gpu=uuid,driver_version --format=csv,noheader,nounits > "$OUT/device-identity.txt"
mkdir "$OUT/home" "$OUT/tmp" "$OUT/cuda-cache" "$OUT/cache"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.log" 2>&1
(cd "$ADAPTER_DIR" && sha256sum -c SHA256SUMS) > "$OUT/adapter-check.log" 2>&1
sha256sum "$SCRIPT" "$E/run-qualification.sh" "$X" "$PTX" "$ADAPTER" "$BUNDLE/SHA256SUMS" "$ADAPTER_DIR/SHA256SUMS" "$BUNDLE/SOURCE_REVISION" "$COMMANDS" "$MANIFEST" "$ART" "$TOKENIZER" "$ENGINE" "$ADAPTER_DIR/link.libs" "$FIX/manifest.json" "$FIX"/{ok,digit,planet,yes}.txt > "$OUT/inputs.sha256"
inputs_ready=1
export RT OUT BUNDLE ADAPTER_DIR X PTX ADAPTER COMMANDS MANIFEST FIX ART TOKENIZER ENGINE
python3 - <<'PY' > "$OUT/collector.log" 2>&1
import hashlib, json, os, pathlib, shlex, struct, subprocess, sys

e = os.environ
out, fix = pathlib.Path(e['OUT']), pathlib.Path(e['FIX'])
names = ['ok', 'digit', 'planet', 'yes']
answers = dict(zip(names, ['OK', '4', 'Earth', 'Yes']))
pins = dict(zip(names, ['3933509266afbf892863c11a531384a1a657ae52e30e382562b93bad93ae27c7', 'dab40215ab06953ebc0fb650026902189cd767ffc21afdfffb9bf90fb9f7014e', 'ec4b48cdb8c3164ccfe4fb56e885ddb3f87cb45a6d8a16d811e7b21852254ee6', 'cd36574671fa4799e258b41123e4944b833f7654d2ddec389946064776994f5b']))
def require(value, message):
    if not value: raise ValueError(message)
def pairs(xs):
    d = {}
    for k, v in xs:
        require(k not in d, 'duplicate JSON field: ' + k); d[k] = v
    return d
def load(path):
    with open(path) as f: return json.load(f, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''): h.update(b)
    return h.hexdigest()
def write(path, data):
    with open(path, 'x') as f: json.dump(data, f, indent=2); f.write('\n')
def answer_ids_from_vocab(tokenizer, answer_text):
    vocab = tokenizer['model']['vocab']; result = {}
    for name, text in answer_text.items():
        token = vocab.get(text)
        require(type(token) is int and 0 <= token < 2**32, 'missing or invalid answer vocabulary token: ' + text)
        result[name] = token
    return result
def frozen_env(env, profile, out):
    require(all(isinstance(p, list) and len(p) == 2 and all(isinstance(v, str) and '\n' not in v and '\x00' not in v for v in p) for p in env), 'environment vector')
    env = pairs(env); require(env.get('MESH_SPECIALIZE_SPECULATION') == ('off' if profile == 'bf16-off' else 'mtp4') and profile in ('bf16-off', 'bf16-mtp4') and env.get('MESH_SPECIALIZE_KV_DTYPE') == 'bf16', 'profile env')
    for k, v in [('TMPDIR','tmp'), ('CUDA_CACHE_PATH','cuda-cache'), ('XDG_CACHE_HOME','cache')]:
        require(k in env, 'missing environment ' + k); env[k] = str(out / v)
    return env
def embedded_hash(path):
    with open(path, 'rb') as f:
        hdr = f.read(32); require(len(hdr) == 32 and hdr[:8] == b'NINFER\0\x03', 'artifact header')
        size = struct.unpack('<Q', hdr[8:16])[0]; require(0 < size <= 4194304, 'directory size')
        d = json.loads(f.read(size), object_pairs_hook=pairs)
        target = d['components']['text']['resources']['tokenizer.json']
        objs = [o for o in d['objects'] if o['id'] == target and o['kind'] == 'resource']
        require(len(objs) == 1, 'ambiguous tokenizer resource'); obj = objs[0]
        offset, count = obj['offset'], obj['bytes']; start = (32 + size + 4095) // 4096 * 4096 + offset
        require(type(offset) is int and type(count) is int and offset >= 0 and count > 0 and start + count <= os.fstat(f.fileno()).st_size, 'tokenizer bounds')
        f.seek(start); h = hashlib.sha256()
        while count:
            b = f.read(min(count, 65536)); require(bool(b), 'truncated tokenizer'); h.update(b); count -= len(b)
        return h.hexdigest()
try:
    m, plan, fixtures = load(e['MANIFEST']), load(e['COMMANDS']), load(fix / 'manifest.json')
    ours, ref = m['builds']['ours'], m['builds']['ninfer']
    require(ours['source_revision'] == 'd7129544895bf001b2882e4f929a379fc3e58433', 'revision')
    require(pathlib.Path(e['BUNDLE'], 'SOURCE_REVISION').read_text().strip() == ours['source_revision'], 'bundle revision')
    for actual, expected in [(sha(e['X']), ours['executable_sha256']), (sha(e['PTX']), ours['ptx_sha256']), (sha(pathlib.Path(e['BUNDLE'], 'SHA256SUMS')), ours['build_receipt_sha256']), (sha(pathlib.Path(e['ADAPTER_DIR'], 'SHA256SUMS')), ref['build_receipt_sha256']), (sha(e['ART']), ours['model_sha256']), (sha(e['ART']), ref['model_sha256'])]: require(actual == expected, 'identity mismatch')
    toksha = sha(e['TOKENIZER']); require(toksha == embedded_hash(e['ART']) == ours['tokenizer_sha256'] == ref['tokenizer_sha256'] == fixtures['tokenizer_sha256'], 'tokenizer mismatch')
    require(out.joinpath('device-identity.txt').read_text().split(',')[0].strip() == ours['gpu_uuid'] == ref['gpu_uuid'], 'GPU UUID mismatch')
    require(ref['source_revision'] == '2c94555b8a74c3feff25df8a50b767c22961e559', 'reference revision')
    links = shlex.split(pathlib.Path(e['ADAPTER_DIR'], 'link.libs').read_text().replace('$$', '$'))
    engines = [v for v in links if v.endswith('src/runtime/libninfer_engine.a')]
    build = pathlib.Path(e['ENGINE']).parents[2]
    require(len(engines) == 1 and (build / engines[0]).resolve() == pathlib.Path(e['ENGINE']).resolve() and sha(e['ENGINE']) == ref['ptx_sha256'], 'reference engine link identity')
    ps = fixtures['prompts']; require(len(ps) == 4 and {p['name'] for p in ps} == set(names), 'fixture names')
    prompts = {}
    for p in ps:
        n = p['name']; raw = (fix / (n + '.txt')).read_bytes(); ts = p['tokens']
        require(hashlib.sha256(raw).hexdigest() == p['file_sha256'] == pins[n], 'fixture text hash')
        require(isinstance(ts, list) and ts and all(type(t) is int and 0 <= t < 2**32 for t in ts), 'fixture tokens')
        packed = b''.join(struct.pack('<I', t) for t in ts)
        require(hashlib.sha256(packed).hexdigest() == p['tokens_sha256_le_u32'] and len(ts) == p['prompt_tokens'], 'fixture token hash')
        require([int(x) for x in raw.decode('ascii').strip().split(',')] == ts, 'fixture text tokens'); prompts[n] = ts
    answer_ids = answer_ids_from_vocab(load(e['TOKENIZER']), answers)
    write(out / 'fixtures.json', {'prompts': prompts, 'answer_text': answers, 'answer_first_ids': answer_ids, 'tokenizer_sha256': toksha})
    write(out / 'sequence.json', {'prompts': [prompts[n] for n in names]})
    (out / 'first.u32').write_bytes(b''.join(struct.pack('<I', t) for t in prompts['ok']))
    selected = {}
    for profile in ['bf16-off', 'bf16-mtp4']:
        jobs = [j for j in plan['jobs'] if j['side'] == 'ours' and j['pair'] == 0 and j['pair_position'] == 0 and j['cell'] == {'profile': profile, 'input_tokens': 106}]
        require(len(jobs) == 1, 'ambiguous frozen ours job'); job = jobs[0]
        require(job['executable'] == e['X'], 'frozen executable')
        ja = job['args']
        for flag, value in [('--artifact',e['ART']), ('--ptx',e['PTX']), ('--profile',profile), ('--input-tokens','106'), ('--pair','0'), ('--pair-position','0')]:
            require(ja.count(flag) == 1 and ja[ja.index(flag) + 1] == value, 'frozen job argument ' + flag)
        selected[profile] = frozen_env(job['env'], profile, out)
    js = [j for j in plan['jobs'] if j['side'] == 'ninfer' and j['pair'] == 0 and j['cell'] == {'profile': 'bf16-off', 'input_tokens': 106}]
    require(len(js) == 1, 'ambiguous reference job'); args = js[0]['args']
    def arg(flag):
        require(args.count(flag) == 1, 'reference argument ' + flag); return args[args.index(flag) + 1]
    require(arg('--adapter') == e['ADAPTER'] and arg('--artifact') == e['ART'], 'adapter or model path')
    lib = arg('--library-path'); require(all(pathlib.Path(p).is_absolute() and pathlib.Path(p).is_dir() for p in lib.split(':')), 'library path')
    write(out / 'frozen-jobs.json', {'ours': [j for j in plan['jobs'] if j['side'] == 'ours' and j['pair'] == 0 and j['cell'] in [{'profile': p, 'input_tokens': 106} for p in selected]], 'ninfer': js[0]})
    write(out / 'identities.json', {'model_sha256': sha(e['ART']), 'tokenizer_sha256': toksha, 'xtask_sha256': sha(e['X']), 'ptx_sha256': sha(e['PTX']), 'adapter_sha256': sha(e['ADAPTER']), 'engine_sha256': sha(e['ENGINE']), 'link_libs_sha256': sha(pathlib.Path(e['ADAPTER_DIR'], 'link.libs')), 'library_path': lib, 'manifest_sha256': sha(e['MANIFEST']), 'commands_sha256': sha(e['COMMANDS'])})
    exits = {}
    def run(stem, env, argv):
        write(out / (stem + '.invocation.json'), {'environment': env, 'argv': argv})
        (out / (stem + '.command')).write_text(shlex.join(['env', '-i'] + [k + '=' + v for k,v in env.items()] + argv) + '\n')
        with open(out / (stem + '.log'), 'xb') as log:
            try: rc = subprocess.run(argv, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
            except OSError as err: log.write((repr(err) + '\n').encode()); rc = 127
        exits[stem] = rc; (out / (stem + '.exit-code')).write_text(str(rc) + '\n')
    for arm, profile in [('control','bf16-off'), ('candidate','bf16-mtp4')]:
        for n in names:
            stem = 'ours-' + arm + '-' + n
            run(stem, selected[profile], [e['X'], 'specialize', 'qwen-model-bench', '--artifact', e['ART'], '--tokens', '@' + str(fix / (n + '.txt')), '--output-tokens', '16', '--repetitions', '1', '--ptx', e['PTX'], '--device', '0', '--output', str(out / (stem + '.json')), '--capacity', '40960'])
    run('ninfer', {'LD_LIBRARY_PATH': lib, 'CUDA_VISIBLE_DEVICES': '0'}, [e['ADAPTER'], '--artifact', e['ART'], '--tokens', str(out / 'first.u32'), '--sequence', str(out / 'sequence.json'), '--device', '0', '--max-context', '40960', '--prefill-chunk', '2048', '--kv', 'bf16', '--speculation', '0', '--proposal-head', 'full', '--output-tokens', '16', '--temperature', '0', '--seed', '1', '--allow-prefix-reuse', 'false', '--stop', 'none', '--warmup-output-tokens', '2', '--warmup', '1', '--repetitions', '1', '--output', str(out / 'adapter-report.json')])
    items, errors = {}, []
    try:
        reference = load(out / 'adapter-report.json'); require(reference.get('completed') is True and reference.get('reference_head') == ref['source_revision'] and len(reference['repetitions']) == 4, 'adapter report identity or count')
    except Exception as exc: errors.append('adapter: ' + str(exc)); reference = None
    for i, n in enumerate(names):
        item = {'expected_first_id': answer_ids[n], 'answer': answers[n]}
        for arm in ['control', 'candidate', 'reference']:
            try:
                if arm == 'reference':
                    require(reference is not None and exits['ninfer'] == 0, 'adapter failed'); rep = reference['repetitions'][i]
                else:
                    stem = 'ours-' + arm + '-' + n; require(exits[stem] == 0, 'process failed'); report = load(out / (stem + '.json'))
                    require(report.get('completed') is True and report.get('prompt_token_ids') == prompts[n] and report.get('executable_sha256') == ours['executable_sha256'] and report.get('ptx_sha256') == ours['ptx_sha256'] and len(report['repetitions']) == 1, 'ours report identity'); rep = report['repetitions'][0]
                if arm == 'reference': require(rep['prompt_token_ids'] == prompts[n], 'reference prompt mismatch')
                ids = rep['generated_token_ids']; require(isinstance(ids, list) and ids and all(type(t) is int and 0 <= t < 2**32 for t in ids), 'generated tokens')
                item[arm] = {'first_id': ids[0], 'correct': ids[0] == answer_ids[n], 'generated_token_ids': ids}
            except Exception as exc: errors.append(n + '/' + arm + ': ' + str(exc))
        items[n] = item
    complete = not errors and len(exits) == 9 and all(x == 0 for x in exits.values())
    aggregate = {a + '_correct': all(items[n][a]['correct'] for n in names) if complete else None for a in ['control', 'candidate', 'reference']}
    accepted = (not aggregate['control_correct'] or aggregate['candidate_correct']) and (not aggregate['reference_correct'] or aggregate['candidate_correct']) if complete else None
    result = {'schema': 'current-task-smoke-v1', 'scope': 'four-item first-token smoke, not task accuracy or capability benchmark', 'complete': complete, 'candidate_not_worse': accepted, 'process_exits': exits, 'items': items, **aggregate, 'dispatch_count': 12 if complete else None, 'dispatch_unit': 'observed arm/item results', 'errors': errors}
    write(out / 'task-smoke.json', result)
    require(complete, 'incomplete or failed reports; see task-smoke.json')
    require(accepted, 'candidate worse than control or reference; see task-smoke.json')
except Exception as exc:
    (out / 'error.txt').write_text(type(exc).__name__ + ': ' + str(exc) + '\n')
    print('TASK_SMOKE_FAIL:', exc, file=sys.stderr); sys.exit(1)
print('TASK_SMOKE_COLLECTED', out / 'task-smoke.json')
PY
