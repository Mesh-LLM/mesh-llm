#!/usr/bin/env python3
"""Offline export: ROOT AUTH NEWOUT (absolute paths; NEWOUT must not exist).

ROOT retains commands.json and parity-run/{manifest.json,commands.json,attempts/}.
AUTH is caller-supplied, externally authenticated provenance, not a runner schema:
  manifest, inventory, external_review, source_listing, build_receipt,
  source_revision: each {path,sha256}; source_root: absolute frozen source tree.
inventory is a sha256sum consistency index covering EVERY consumed input except
AUTH itself and inventory; it may be computed after the run from retained files.
Original process command/status/launch/raw receipts must not be reconstructed.
External review authenticates those retained receipts and their source/build chain.
source_listing is the original sorted Rust-source
sha256sum listing; its byte digest must equal ours.source_tree_sha256. The original
build_receipt digest must match ours.build_receipt_sha256. source_revision contains
the original revision. Inventory paths may be absolute or relative to ROOT.

The caller must authenticate AUTH, the frozen manifest, and inventory externally.
Hashes check consistency, NOT build causality, authenticity, or truthful process
capture. external_review must be nonempty original evidence of that source/build
link. No reconstruction of missing receipts. No inference executable is launched.
Only generation keys are exported; C1 stays false and C2 INCOMPLETE. Failure
retains vectors and first differences but emits no completed quality rows.
"""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location('nll_inputs', Path(__file__).with_name('current-nll-quality-rows.py'))
_nll = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_nll)
Inputs, need, digest, absolute = _nll.Inputs, _nll.need, _nll.digest, _nll.absolute


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_nll.json.dumps(value, indent=2, sort_keys=True) + '\n')


def loop8(tokens):
    return any(tokens[i:i+8] == tokens[i+8:i+16] == tokens[i+16:i+24]
               for i in range(max(len(tokens)-23, 0)))


def runaway(tokens):
    return any(all(t >= 248044 for t in tokens[i:i+8]) for i in range(max(len(tokens)-7, 0)))


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                min(len(a), len(b)) if len(a) != len(b) else None)


def ids(value):
    need(type(value) is list and all(type(x) is int and 0 <= x < 2**32 for x in value), 'invalid token IDs')
    return value


def token_hash(value):
    return hashlib.sha256(b''.join(struct.pack('<I', x) for x in ids(value))).hexdigest()


def request(raw, receipt, cell, status, role):
    tokens = ids(raw['generated_token_ids'])
    timing = raw['request_timing']
    enter, first, last, end = [timing[k] for k in ('request_enter_ns', 'first_accepted_output_ns',
                                                 'last_accepted_output_ns', 'result_return_ns')]
    need(all(type(x) is int for x in (enter, first, last, end)) and 0 <= enter <= first < last <= end,
         'invalid timing boundaries')
    need(timing['contract'] == 'raw-ids-call-return-v2' and timing['retained_outputs'] == len(tokens)
         and timing['request_wall_ns'] == end-enter and timing['accepted_output_wall_ns'] == last-first,
         'raw timing mismatch')
    need(raw['final_cursor_past'] == cell['key']['input_tokens'] + len(tokens)-1, 'cursor mismatch')
    need(('input_token_ids' in raw if role == 'warmup' else True)
         and raw.get('input_token_ids', cell['prompt_token_ids']) == cell['prompt_token_ids'], 'raw input mismatch')
    spec = raw.get('speculation')
    depth = cell['resolved']['mtp_depth']
    need((spec is not None) == (depth > 0), 'missing/unexpected speculation')
    if spec is not None:
        need(spec['depth'] == depth and spec['stopped'] is False and spec['discarded_after_stop'] == 0,
             'speculation stop/depth mismatch')
    need(receipt['schema'] == 'ninfer-parity-v2' and receipt['role'] == role and receipt['side'] == 'ours'
         and receipt['completed'] is True and receipt['exit_code'] == status['exit_code'] == 0,
         'incomplete/nonzero receipt')
    need(receipt['cell'] == cell['key'] and receipt['resolved'] == cell['resolved'], 'cell/resolved mismatch')
    need(receipt['prompt_token_ids'] == cell['prompt_token_ids'] and receipt['prompt_sha256'] == cell['prompt_sha256']
         and receipt['prepared_prompt_count'] == len(cell['prompt_token_ids']), 'receipt prompt mismatch')
    need(receipt['generated_token_ids'] == tokens and receipt['actual_output_count'] == len(tokens)
         and receipt['finish_reason'] == 'length' and receipt['reused_prompt_tokens'] == 0, 'receipt IDs mismatch')
    need(receipt['request_enter_ns'] == enter and receipt['result_return_ns'] == end
         and receipt['request_wall_ns'] == end-enter, 'receipt timing mismatch')
    need(receipt['request_id'] == receipt['result_request_id'] == receipt['receipt_id']
         and bool(receipt['receipt_id']), 'request identity mismatch')
    return tokens


def observed(inputs, root, manifest, index, job, cell):
    ours, resolved = manifest['builds']['ours'], cell['resolved']
    attempt = root / 'parity-run/attempts' / f'{index:04}'
    need(inputs.json(attempt / 'command.json') == job, 'actual command differs from plan')
    status = inputs.json(attempt / 'status.json')
    for name in ('stdout', 'stderr'):
        inputs.file(attempt / name)
    need(status['job_index'] == index and status['observed_pair_position'] == job['pair_position'] == index % 2
         and status['success'] is True and status['exit_code'] == 0 and status['error'] is None
         and type(status['process_id']) is int and status['process_id'] > 0, 'failed/mismatched original process')
    args = job['args']
    flags = ('--manifest', '--profile', '--input-tokens', '--pair', '--pair-position', '--artifact', '--ptx', '--output')
    need(args[:2] == ['specialize', 'parity-bench-ours'] and len(args) == 18
         and args[2::2] == list(flags), 'unexpected producer argv')
    options = dict(zip(flags, args[3::2]))
    need(inputs.json(absolute(options['--manifest'])) == manifest, 'producer manifest mismatch')
    need(options['--profile'] == cell['key']['profile'] and options['--input-tokens'] == str(cell['key']['input_tokens'])
         and options['--pair'] == str(job['pair']) and options['--pair-position'] == str(job['pair_position'])
         and options['--output'] == job['receipt_directory'], 'producer argument binding mismatch')
    for path, field in ((job['executable'], 'executable_sha256'), (options['--ptx'], 'ptx_sha256'),
                        (options['--artifact'], 'model_sha256')):
        inputs.file(absolute(path), ours[field])
    env = dict(job['env'])
    need(len(env) == len(job['env']), 'duplicate environment key')
    directory = absolute(job['receipt_directory'])
    need(directory.is_relative_to(root / 'parity-run'), 'receipt outside frozen run')
    launch = inputs.json(directory / 'launch.json')
    raw = inputs.json(directory / 'raw.json')
    need(launch == dict(cell=job['cell'], pair=job['pair'], pair_position=job['pair_position'],
                        exit_code=0, raw_sha256=digest(directory / 'raw.json')), 'launch/raw hash mismatch')
    need(raw['completed'] is True and raw['process_id'] == status['process_id']
         and raw['model_source']['source_dirty'] is False, 'raw completion/process mismatch')
    for value, field in ((raw['executable_sha256'], 'executable_sha256'), (raw['ptx_sha256'], 'ptx_sha256'),
                         (raw['model_source']['source_sha256'], 'model_sha256'),
                         (raw['raw_token_identity']['tokenizer_sha256'], 'tokenizer_sha256'),
                         (raw['device']['uuid'], 'gpu_uuid'), (str(raw['device']['driver_version']), 'driver')):
        need(value == ours[field], 'raw build mismatch: ' + field)
    need(raw['prompt_token_ids'] == cell['prompt_token_ids'] and raw['fixed_output_tokens'] == cell['output_tokens'] == 256
         and raw['configured_capacity'] == resolved['capacity'] and raw['repetition_count'] == len(raw['repetitions']) == 1,
         'raw prompt/capacity/output mismatch')
    execution = raw['execution']
    need(execution['execution'] == 'stream' and execution.get('sampling') is None and execution.get('prefix_cache') is None
         and raw['gpu_greedy'] is True, 'raw execution mismatch')
    stream = execution['stream_forward']
    need(stream['kv_dtype'] == resolved['kv'] and stream['stream_max_rows'] == resolved['chunk_rows'] == 2048
         and stream['max_rows'] == min(cell['key']['input_tokens'], 2048), 'raw stream mismatch')
    identity = raw['raw_token_identity']
    need(identity['head'] == resolved['head'] and identity['head_domain_sha256'] == resolved['head_domain_sha256']
         and identity['prompt_transform'] == resolved['bos_policy'] and raw['speculation_mode'] ==
         ('mtp4' if resolved['mtp_depth'] == 4 else 'off'), 'raw proposal mismatch')
    selectors = raw['benchmark_selectors']
    for name in selectors:
        need(selectors[name] == env.get(name), 'selector/command mismatch: ' + name)
    need(selectors['MESH_SPECIALIZE_BENCH_TIMING'] == 'raw-ids-v2'
         and selectors['MESH_SPECIALIZE_SAMPLING'] is None and selectors['MESH_SPECIALIZE_PREFIX_CACHE'] is None
         and (selectors['MESH_SPECIALIZE_DECODE_GRAPH'] or 'auto') == resolved['graph']
         and (selectors['MESH_SPECIALIZE_VERIFY_GRAPH'] or 'auto') == resolved['graph']
         and (selectors['MESH_SPECIALIZE_DEVICE_POOL'] != 'off') == resolved['allocation_reuse']
         and (selectors['MESH_SPECIALIZE_SPECULATION_STOP'] or 'none') == 'none', 'selector mismatch')
    receipts = [inputs.json(directory / (role + '.json')) for role in ('warmup', 'measured')]
    for role, receipt, native in zip(('warmup', 'measured'), receipts, [raw['warmup'], raw['repetitions'][0]]):
        need(receipt['build'] == ours and receipt['pair'] == job['pair'] and receipt['pair_position'] == job['pair_position']
             and receipt['process_id'] == f"ours-{status['process_id']}", 'receipt build/process mismatch')
        request(native, receipt, cell, status, role)
    need(receipts[1]['warmup_request_id'] == receipts[0]['request_id'], 'warmup request mismatch')
    return receipts[1]['generated_token_ids'], raw['repetitions'][0].get('speculation')


def export(root, auth_path, out):
    need(not out.exists(), 'output already exists')
    out.mkdir(parents=True)
    inputs, records, rows = Inputs(), {}, []
    error = None
    try:
        auth = inputs.json(auth_path)
        manifest = inputs.json(root / 'parity-run/manifest.json')
        inputs.ref(auth['manifest'])
        need(digest(auth['manifest']['path']) == digest(root / 'parity-run/manifest.json'), 'authenticated manifest mismatch')
        inventory_path = inputs.ref(auth['inventory'])
        inventory = inputs.sums(inventory_path, root)
        need(inputs.ref(auth['external_review']).read_text().strip(), 'empty external review')
        ours = manifest['builds']['ours']
        for name, field in (('source_listing', 'source_tree_sha256'), ('build_receipt', 'build_receipt_sha256')):
            need(digest(inputs.ref(auth[name])) == ours[field], 'wrong build: ' + field)
        inputs.sums(Path(auth['source_listing']['path']), absolute(auth['source_root']))
        need(inputs.ref(auth['source_revision']).read_text().strip() == ours['source_revision'], 'source revision mismatch')
        plan = inputs.json(root / 'commands.json')
        need(plan == inputs.json(root / 'parity-run/commands.json') and plan['schema'] == 'ninfer-parity-commands-v1', 'archived plan mismatch')
        need(manifest['pairs'] == 7, 'seven matrix repeats required')
        keys = [k for k in manifest['required_quality'] if k['kind'] == 'generation']
        expected = [dict(kind='generation', stack='default', kv=kv, context=0, stride=0, domain='case', mode='mtp4',
                         case='256-token-continuation') for kv in ('bf16', 'fp8')]
        need(sorted(keys, key=lambda k: k['kv']) == expected, 'generation key coverage mismatch')
        for key in keys:
            kv, prompts = key['kv'], {}
            records[kv] = dict(key=key, per_prompt=prompts)
            dispatch = 0
            for n in (106, 512):
                arms = prompts[str(n)] = {}
                for arm, suffix in (('control', 'off'), ('candidate', 'mtp4')):
                    profile = kv + '-' + suffix
                    cells = [c for c in manifest['cells'] if c['key'] == dict(profile=profile, input_tokens=n)]
                    need(len(cells) == 1, 'missing/ambiguous cell')
                    cell = cells[0]
                    need(len(ids(cell['prompt_token_ids'])) == n and token_hash(cell['prompt_token_ids']) == cell['prompt_sha256'], 'cell prompt hash mismatch')
                    need(cell['resolved']['kv'] == kv and cell['resolved']['mtp_depth'] == (4 if suffix == 'mtp4' else 0), 'profile mismatch')
                    resolved = cell['resolved']
                    need(resolved['head'] == ('full' if suffix == 'off' else 'optimized')
                         and resolved['sampling'] == 'greedy-temperature0-penalties0-seed0'
                         and resolved['stop_policy'] == 'fixed-output-ignore-eos'
                         and resolved['bos_policy'] == 'raw-ids-no-transform', 'resolved generation policy mismatch')
                    repeats = arms[arm] = []
                    for pair in range(7):
                        jobs = [(i, j) for i, j in enumerate(plan['jobs']) if j['side'] == 'ours' and j['cell'] == cell['key'] and j['pair'] == pair]
                        need(len(jobs) == 1, 'missing/ambiguous repeat pair ' + str(pair))
                        i, job = jobs[0]
                        tokens, spec = observed(inputs, root, manifest, i, job, cell)
                        repeats.append(dict(pair=pair, token_ids=tokens, first_difference=first_difference(tokens, repeats[0]['token_ids']) if pair else None))
                        if pair == 0 and arm == 'candidate' and n == 512:
                            dispatch = spec['rounds']
                            need(type(dispatch) is int and dispatch > 0, 'missing/nonpositive speculation rounds')
                prompts[str(n)]['first_divergence_index'] = first_difference(arms['control'][0]['token_ids'], arms['candidate'][0]['token_ids'])
            record = records[kv]
            failures = []
            for p in prompts.values():
                control, candidate = [p[a][0]['token_ids'] for a in ('control', 'candidate')]
                if p['first_divergence_index'] is not None:
                    failures.append('ordinary/speculative continuation mismatch')
                for arm in ('control', 'candidate'):
                    if any(len(r['token_ids']) != 256 or r['first_difference'] is not None for r in p[arm]):
                        failures.append('output length/repeat determinism mismatch')
                if runaway(candidate) or (loop8(candidate) and not loop8(control)):
                    failures.append('generation degeneration')
            record['failures'] = failures
            record['dispatch_field'] = 'raw.json.repetitions[0].speculation.rounds (512 candidate pair 0)'
            record['dispatch_count'] = dispatch
        for path in inputs.hashes:
            if path not in (auth_path.resolve(), inventory_path.resolve()):
                inputs.covered(inventory, path)
        inputs.recheck()
        need(not any(r['failures'] for r in records.values()), 'generation predicates failed; see diagnostics.json')
        for kv, record in records.items():
            rid = 'quality-generation-' + kv + '-mtp4-256-token-continuation'
            path = out / 'rows' / (rid + '.json')
            record['artifacts'] = inputs.refs()
            write(path, record)
            main = record['per_prompt']['512']
            rows.append(dict(schema='ninfer-parity-v2', key=record['key'], receipt_id=rid,
                source_sha256=ours['source_tree_sha256'], raw_output_sha256=digest(path), completed=True, exit_code=0,
                dispatch_count=record['dispatch_count'], evidence=dict(kind='generation', mtp=True,
                    token_ids=main['candidate'][0]['token_ids'], control_token_ids=main['control'][0]['token_ids'],
                    runaway_special_tokens=False, novel_repeated_eightgram=False)))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as failure:
        error = str(failure)
    write(out / 'diagnostics.json', dict(error=error, records=records))
    write(out / 'quality-generation.json', rows)
    write(out / 'quality-provenance.json', dict(coverage='partial2of68', exported_rows=len(rows), required_rows=68,
        c1_identity_established=False, c2_verdict='INCOMPLETE', full_qualification_established=False,
        error=error, artifacts=inputs.refs(), exporter_sha256=digest(Path(__file__)),
        quality_sha256=digest(out / 'quality-generation.json'),
        authenticity='Externally authenticated manifest/inventory required; consistency only, not build causality'))
    need(error is None, error)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'auth', 'newout'):
        parser.add_argument(name, type=absolute)
    args = parser.parse_args()
    try:
        export(args.root, args.auth, args.newout)
    except (ValueError, OSError) as error:
        parser.exit(1, f'GENERATION_EXPORT_REJECTED: {error}\n')
