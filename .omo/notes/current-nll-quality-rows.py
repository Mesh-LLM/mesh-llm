#!/usr/bin/env python3
"""CPU-only current NLL export. Usage (all paths absolute, NEWOUT nonexistent):
  python3 current-nll-quality-rows.py MANIFEST QUALIFICATION_ROOT CURRENT_BUNDLE \
      SOURCE_TREE REFERENCE_PROVENANCE NEWOUT

Requires Python >=3.11 and existing jq. Executes only jq and the reviewed CPU
comparator, never inference binaries. Output covers 60/68 keys, C2 INCOMPLETE,
C1 not established. Only the 42 contributing quality rows must pass; full 406
qualification is a separate requirement. No identity or process-exit waiver.

Ours uses actual attention bundle SHA256SUMS, SOURCE_REVISION,
build-inputs.sha256 (original tar/build script), source-inputs.sha256, xtask,
probes.ptx and compare_scores.py. Frozen source is compared to the original tar.
Hashes do not authenticate the build or prove authorship.

REFERENCE_PROVENANCE retains existing ninfer-parity-reference-contract-v2
fields: reference_head, model_sha256, source_hashes, observed_binary_hashes
(objects), observed_environment. Its original INCOMPLETE status is not changed.
The existing contract alone cannot establish the NLL reference chain.

Required caller-supplied nll_evidence extension, NOT an existing producer schema
or self-certifying authenticity statement:
  source_root: absolute original NInfer source directory
  driver_api: CUDA API integer string matching Manifest.driver (distinct from
    observed_environment.driver, which is a display version)
  source_archive, build_receipt, scorer, engine, model, tokenizer, corpus,
  gpu_evidence, external_review: each {path:absolute, sha256:hex}
  reports: six objects, each exactly kv, context, stride, report, command, log,
    exit_code, inputs; last five fields are {path:absolute, sha256:hex}

source_archive is the original git archive bound by NInfer source_tree_sha256;
build_receipt is the original checksum inventory binding scorer and engine.
Report inputs inventories bind original scorer/model/corpus. command contains
original native scorer argv without timeout; exit_code contains original decimal
process status. Existing run-reference-quality.sh does NOT capture these per-run
original command/exit artifacts. Its reports alone are blocked: never reconstruct
missing originals and claim authenticity. external_review is a nonempty original
review of source/build/scorer linkage, driver API/display correspondence, and
model/tokenizer/corpus equivalence. This exporter checks hash links, NOT the truth
or authenticity of that review, GPU observations or process status capture.
Missing original reference evidence rejects. Synthetic test receipts are only
fixtures, never eligible as real quality evidence.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025'
COMPARATOR = ROOT / 'crates/mesh-specialize/validation/scripts/compare_scores.py'
WINDOWS = ((512, 256), (4096, 2048), (8192, 4096))
ARMS = ('off', 'on', 'repeat', 'on-decode', 'repeat-decode', 'compare', 'compare-decode')
DOMAINS = dict(zip(('wikitext-00', 'pg19-00', 'zhwiki-00', 'ninfer-00'),
                   ('english_reference', 'english_long_form', 'chinese_reference', 'ninfer_code')))
RUST_ROOTS = ('crates/mesh-specialize/src', 'crates/mesh-specialize/reference', 'tools/xtask/src')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def absolute(value):
    path = Path(value)
    need(path.is_absolute(), 'absolute path required: ' + str(path))
    return path


def pairs(items):
    result = {}
    for key, value in items:
        need(key not in result, 'duplicate JSON field: ' + key)
        result[key] = value
    return result


def finite(value):
    value = float(value)
    need(math.isfinite(value), 'nonfinite JSON number')
    return value


def parse(text):
    return json.loads(text, object_pairs_hook=pairs, parse_float=finite,
                      parse_constant=lambda v: need(False, 'nonfinite JSON: ' + v))


def fields(value, names):
    need(type(value) is dict and set(value) == set(names), 'unexpected/missing fields')


class Inputs:
    def __init__(self):
        self.hashes = {}

    def file(self, path, expected=None):
        path = absolute(path).resolve(strict=True)
        need(path.is_file(), 'not a regular file: ' + str(path))
        sha = digest(path)
        if expected is not None:
            need(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected), 'invalid hash')
            need(sha == expected, 'hash mismatch: ' + str(path))
        need(path not in self.hashes or self.hashes[path] == sha, 'input changed: ' + str(path))
        self.hashes[path] = sha
        return path

    def ref(self, value):
        fields(value, ('path', 'sha256'))
        return self.file(value['path'], value['sha256'])

    def json(self, path):
        return parse(self.file(path).read_text())

    def sums(self, path, base):
        result = {}
        for line in self.file(path).read_text().splitlines():
            match = re.fullmatch(r'([0-9a-f]{64}) [ *](.+)', line)
            need(match is not None, 'unsupported sha256sum line')
            sha, name = match.groups()
            relative = Path(name)
            need('\\' not in name and '..' not in relative.parts, 'unsupported checksum path')
            target = (relative if relative.is_absolute() else base / relative).resolve(strict=True)
            need(target not in result or result[target] == sha, 'conflicting checksum path')
            result[target] = sha
            self.file(target, sha)
        need(result, 'empty checksum inventory')
        return result

    def covered(self, inventory, path):
        path = absolute(path).resolve(strict=True)
        need(path in inventory, 'unbound inventory path: ' + str(path))
        return self.file(path, inventory[path])

    def deployed(self, inventory, reviewed):
        expected = digest(self.file(reviewed))
        matches = [p for p, sha in inventory.items() if p.name == reviewed.name and sha == expected]
        need(len(matches) == 1, 'missing/ambiguous deployed ' + reviewed.name)
        return self.covered(inventory, matches[0])

    def recheck(self):
        for path, sha in self.hashes.items():
            need(digest(path) == sha, 'input changed during export: ' + str(path))

    def refs(self):
        return [dict(path=str(p), sha256=sha) for p, sha in sorted(self.hashes.items())]


def archive_matches(archive, tree):
    names = set()
    with tarfile.open(archive, 'r:*') as source:
        for member in source:
            relative = Path(member.name)
            need(not relative.is_absolute() and '..' not in relative.parts, 'unsafe archive member')
            if member.isdir():
                continue
            name = relative.as_posix()
            need(name not in names, 'duplicate archive member')
            names.add(name)
            path = tree / relative
            if member.issym():
                need(path.is_symlink() and str(path.readlink()) == member.linkname, 'archive symlink')
            else:
                need(member.isfile() and path.is_file() and not path.is_symlink(),
                     'unsupported/missing archive member: ' + name)
                with source.extractfile(member) as stream:
                    sha = hashlib.file_digest(stream, 'sha256').hexdigest()
                need(digest(path) == sha, 'archive/source mismatch: ' + name)
    need(names, 'empty source archive')
    return names


def source_digest(tree, archived):
    listing = []
    for root in RUST_ROOTS:
        need((tree / root).is_dir(), 'missing Rust source root')
        listing.extend(p.relative_to(tree).as_posix() for p in (tree / root).rglob('*.rs')
                       if p.is_file())
    need(listing, 'empty Rust source listing')
    sha = hashlib.sha256()
    for name in sorted(listing, key=lambda v: v.encode()):
        need(name in archived and '\\' not in name and '\n' not in name
             and not (tree / name).is_symlink(), 'unbound Rust source')
        sha.update(f'{digest(tree / name)}  {name}\n'.encode())
    return sha.hexdigest()


def expected_keys():
    return [dict(kind='nll', stack='default', kv=kv, context=c, stride=s,
                 domain=d, mode=m, case='frozen-12288-token-streams')
            for kv in ('bf16', 'fp8') for c, s in WINDOWS
            for m in ('verify', 'decode') for d in ('overall', *DOMAINS.values())]


def remaining_keys():
    return [dict(kind=kind, stack='default', kv=kv, context=0, stride=0, domain='case',
                 mode='mtp4' if kind == 'generation' else 'default',
                 case='256-token-continuation' if kind == 'generation' else 'unbound-' + kind)
            for kind, kv in [('generation', 'bf16'), ('generation', 'fp8'),
                             *[(k, 'bf16') for k in
                               ('task', 'operator', 'state', 'memcheck', 'synccheck', 'racecheck')]]]


def key_id(key):
    return json.dumps(key, sort_keys=True, separators=(',', ':'))


def admit_keys(manifest):
    keys = manifest['required_quality']
    need(manifest['schema'] == 'ninfer-parity-v2', 'wrong manifest schema')
    need(len(keys) == 68 and len({key_id(k) for k in keys}) == 68, 'expected 68 unique keys')
    nll = [k for k in keys if k['kind'] == 'nll']
    rest = [k for k in keys if k['kind'] != 'nll']
    need({key_id(k) for k in nll} == {key_id(k) for k in expected_keys()}, 'wrong 60-key contract')
    need({key_id(k) for k in rest} == {key_id(k) for k in remaining_keys()}, 'wrong eight-key contract')
    return nll, rest


def command(path):
    text = Path(path).read_text()
    need("$'" not in text and '\x00' not in text, 'unsupported command quoting')
    return shlex.split(text)


def bind_bundle(inputs, bundle, tree, ours):
    sums = inputs.sums(bundle / 'SHA256SUMS', bundle)
    inputs.file(bundle / 'SHA256SUMS', ours['build_receipt_sha256'])
    for name, field in (('xtask', 'executable_sha256'), ('probes.ptx', 'ptx_sha256')):
        inputs.file(inputs.covered(sums, bundle / name), ours[field])
    revision = inputs.covered(sums, bundle / 'SOURCE_REVISION').read_text().strip()
    need(revision == ours['source_revision'], 'source revision mismatch')
    original = inputs.sums(inputs.covered(sums, bundle / 'build-inputs.sha256'), bundle)
    archives = [p for p in original if p.suffix == '.tar']
    need(len(original) == 2 and len(archives) == 1 and sum(p.suffix == '.sh' for p in original) == 1,
         'missing original archive/build script binding')
    need(archives[0].name == f'final-tree-{revision[:10]}.tar', 'wrong source archive')
    archived = archive_matches(archives[0], tree)
    need(source_digest(tree, archived) == ours['source_tree_sha256'], 'current source digest mismatch')
    inputs.sums(inputs.covered(sums, bundle / 'source-inputs.sha256'), tree)
    comparator = inputs.covered(sums, bundle / 'compare_scores.py')
    need(digest(comparator) == digest(inputs.file(COMPARATOR)), 'unreviewed comparator')
    inputs.file(tree / COMPARATOR.relative_to(ROOT), digest(comparator))
    return comparator


def bind_reference(inputs, document, manifest):
    value = inputs.json(document)
    need(value['schema'] == 'ninfer-parity-reference-contract-v2', 'reference schema')
    ours, build = manifest['builds']['ours'], manifest['builds']['ninfer']
    need(value['reference_head'] == build['source_revision'], 'reference revision')
    need(value['model_sha256'] == build['model_sha256'] == ours['model_sha256'], 'reference model')
    need(build['tokenizer_sha256'] == ours['tokenizer_sha256'], 'reference tokenizer')
    need(type(value['source_hashes']) is dict and value['source_hashes']
         and type(value['observed_binary_hashes']) is dict, 'reference hash objects')
    e = value['nll_evidence']
    names = ('source_archive', 'build_receipt', 'scorer', 'engine', 'model',
             'tokenizer', 'corpus', 'gpu_evidence', 'external_review')
    fields(e, (*names, 'source_root', 'driver_api', 'reports'))
    refs = {name: inputs.ref(e[name]) for name in names}
    need(refs['external_review'].stat().st_size > 0 and refs['gpu_evidence'].stat().st_size > 0,
         'empty external evidence')
    need(value['observed_environment']['gpu_uuid'] == build['gpu_uuid'] == ours['gpu_uuid'], 'GPU')
    need(type(e['driver_api']) is str and e['driver_api'].isdigit()
         and e['driver_api'] == build['driver'] == ours['driver'], 'driver API')
    need(type(value['observed_environment']['driver']) is str
         and value['observed_environment']['driver'], 'missing display driver')
    source = absolute(e['source_root']).resolve(strict=True)
    inputs.file(refs['source_archive'], build['source_tree_sha256'])
    archive_matches(refs['source_archive'], source)
    for name, sha in value['source_hashes'].items():
        relative = Path(name)
        need(not relative.is_absolute() and '..' not in relative.parts, 'source hash path')
        inputs.file(source / relative, sha)
    for name in ('scorer', 'engine'):
        inputs.file(refs[name], value['observed_binary_hashes'][refs[name].relative_to(source).as_posix()])
    need(refs['scorer'].name == 'ninfer-perplexity', 'wrong scorer')
    inputs.file(refs['engine'], build['ptx_sha256'])
    sums = inputs.sums(refs['build_receipt'], source)
    for name in ('scorer', 'engine'):
        inputs.covered(sums, refs[name])
    for name, field in (('model', 'model_sha256'), ('tokenizer', 'tokenizer_sha256')):
        inputs.file(refs[name], build[field])
    reports = {}
    for entry in e['reports']:
        fields(entry, ('kv', 'context', 'stride', 'report', 'command', 'log', 'exit_code', 'inputs'))
        key = entry['kv'], entry['context'], entry['stride']
        need(type(key[1]) is int and type(key[2]) is int and key not in reports, 'reference key')
        a = {n: inputs.ref(entry[n]) for n in ('report', 'command', 'log', 'exit_code', 'inputs')}
        need(a['exit_code'].read_text().strip() == '0', 'nonzero reference original exit')
        sums = inputs.sums(a['inputs'], a['inputs'].parent)
        for name in ('scorer', 'model', 'corpus'):
            inputs.covered(sums, refs[name])
        kv, c, s = key
        need(command(a['command']) == [str(refs['scorer']), str(refs['model']), '--corpus',
             str(refs['corpus']), '--context', str(c), '--stride', str(s), '--kv-dtype', kv,
             '--device', '0', '--output', str(a['report'].parent)], 'reference original command')
        report = inputs.json(a['report'])
        x = report['execution']
        need(x['context_tokens'] == c and x['stride_tokens'] == s
             and x['kv_dtype'] in ([kv, 'fp8-e4m3-r256'] if kv == 'fp8' else [kv]), 'reference execution')
        need(len(report['streams']) == 4 and {v['id'] for v in report['streams']} == set(DOMAINS),
             'ambiguous reference streams')
        reports[key] = a['report']
    need(set(reports) == {(kv, c, s) for kv in ('bf16', 'fp8') for c, s in WINDOWS},
         'missing reference report chain')
    return refs, reports


def admit_selectors(inputs, q, inventory):
    need(inputs.json(inputs.covered(inventory, q / 'candidate-selectors.json')) == {},
         'candidate selectors must be empty')
    p = inputs.json(inputs.covered(inventory, q / 'candidate-selector-provenance.json'))
    need(p['schema'] == 'parity4-candidate-selectors-v1' and p['selectors'] == {}, 'selector provenance')
    if p['source'] == 'absent':
        need(p['input_sha256'] == '', 'absent selector hash')
    else:
        original = inputs.covered(inventory, q / 'candidate-selectors.input.json')
        inputs.file(original, p['input_sha256'])
        need(inputs.json(original) == {}, 'explicit selectors not empty')
        # Runner archives exact original bytes; do not accept a fabricated source name.
        inputs.file(absolute(p['source']), p['input_sha256'])


def qualification_rows(inputs, q):
    wanted = {f'quality/{kv}/{c}/{a}' for kv in ('bf16', 'fp8') for c, _ in WINDOWS for a in ARMS}
    found = {}
    for line in inputs.file(q / 'rows.jsonl').read_text().splitlines():
        row = parse(line)
        if row['id'] not in wanted:
            continue
        need(row['id'] not in found, 'duplicate contributing row')
        need(row['passed'] is True and type(row['exit_code']) is int and row['exit_code'] == 0,
             'failed contributing row')
        stem = q / row['id'].replace('/', '__')
        report = (Path(str(stem) + '.json') if row['id'].split('/')[-1].startswith('compare')
                  else stem / 'manifest.json')
        need(absolute(row['report']).resolve() == report.resolve(), 'report path')
        inputs.file(report, row['report_sha256'])
        sums = inputs.sums(Path(str(stem) + '.sha256'), q)
        for suffix in ('.command', '.log'):
            inputs.covered(sums, Path(str(stem) + suffix))
        found[row['id']] = report
    need(set(found) == wanted, 'missing contributing quality rows')
    return found


def compare_command(inputs, archived, inventory, bundled, directories, ref, mode):
    argv = command(archived.with_suffix('.command'))
    need(len(argv) > 2 and argv[0] == 'python3', 'original Python comparator')
    actual = inputs.covered(inventory, argv[1])
    need(digest(actual) == digest(bundled), 'comparator byte mismatch')
    args = ['--control', str(directories[0]), '--candidate', str(directories[1]),
            '--repeat', str(directories[2]), '--ninfer', str(ref)]
    if mode == 'decode':
        args.append('--decode-only')
    need(argv[2:] == args + ['--output', str(archived)], 'original comparator arguments')
    return actual, args


def check_score(inputs, report, kv, context, stride, arm, control, corpus,
                ours, inventory, dispatch_script, control_path, corpus_path):
    argv = command(Path(str(report.parent) + '.command'))
    need(argv and argv.pop(0) == 'env', 'original env scorer command')
    environment = {}
    while argv and '=' in argv[0]:
        name, value = argv.pop(0).split('=', 1)
        need(name not in environment or environment[name] == value, 'conflicting command environment')
        environment[name] = value
    mode = 'decode' if arm == 'off' or arm.endswith('-decode') else 'verify'
    expected = dict(control[kv]) if arm == 'off' else {}
    expected.update(MESH_SPECIALIZE_SPECULATION='off', MESH_SPECIALIZE_SCORE_MODE=mode,
                    MESH_SPECIALIZE_SCORE_LOGITS_HASH='on')
    need(environment == expected, 'command target/control selectors')
    need(len(argv) == 17 and argv[1:3] == ['specialize', 'qwen-model-score'], 'scorer command')
    inputs.file(inputs.covered(inventory, argv[0]), ours['executable_sha256'])
    flags = ('--artifact', '--streams', '--context', '--stride', '--ptx', '--device', '--output')
    need(tuple(argv[3::2]) == flags, 'score flags')
    args = dict(zip(flags, argv[4::2]))
    need(args['--context'] == str(context) and args['--stride'] == str(stride)
         and args['--device'] == '0' and args['--output'] == str(report.parent), 'score command case')
    inputs.file(inputs.covered(inventory, args['--ptx']), ours['ptx_sha256'])
    inputs.file(inputs.covered(inventory, args['--artifact']), ours['model_sha256'])
    streams = inputs.json(inputs.covered(inventory, args['--streams']))
    need(streams['corpus_id'] == corpus['corpus_id'], 'input corpus')
    actual = []
    for stream in streams['streams']:
        tokens = stream['tokens']
        need(all(type(t) is int and 0 <= t <= 0xffffffff for t in tokens), 'token ID')
        sha = hashlib.sha256(b''.join(t.to_bytes(4, 'little') for t in tokens)).hexdigest()
        actual.append(dict(id=stream['id'], domain=stream['domain'], tokens=len(tokens), sha256_le_u32=sha))
    need(sorted(actual, key=lambda v: v['id']) == sorted(corpus['streams'], key=lambda v: v['id']),
         'input corpus hash')
    value = inputs.json(report)
    need(value['artifact_sha256'] == ours['model_sha256'] and value['ptx_sha256'] == ours['ptx_sha256'],
         'score identity')
    base = dict(MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048',
                MESH_SPECIALIZE_KV_DTYPE=kv)
    base.update(environment)
    observed = dict(value['environment'])
    need(observed.pop('MESH_SPECIALIZE_CANONICAL_TARGET', 'off') == 'off', 'canonical on')
    need(observed == base, 'effective score environment')
    for stream in value['streams']:
        record = Path(stream['records'])
        need(record.name == str(record) and record.suffix == '.bin', 'unsafe score record')
        inputs.file(report.parent / record)
    result = subprocess.run(['jq', '-e', '--arg', 'arm', arm, '--arg', 'kv', kv,
        '--arg', 'mode', mode, '--argjson', 'context', str(context),
        '--slurpfile', 'control', str(control_path), '--slurpfile', 'corpus', str(corpus_path),
        '-f', str(dispatch_script), str(report)], capture_output=True, text=True, timeout=60)
    need(result.returncode == 0, 'score-dispatch rejection: ' + str(report))
    return value


def partition(key, comparison, candidate, repeat):
    domain = key['domain']
    overall = domain == 'overall'
    part = comparison['overall'] if overall else comparison['domains'][domain]
    reference = comparison['ninfer']['candidate']
    need(reference['status'] == 'VALID', 'invalid reference comparison')
    if overall:
        ref = reference['overall']['ninfer_mean_nll']
    else:
        matches = [v for v in reference['streams'] if v['domain'] == domain and DOMAINS.get(v['id']) == domain]
        need(len(matches) == 1, 'ambiguous reference domain')
        ref = matches[0]['ninfer_mean_nll']
    evidence = dict(kind='nll', control=part['control_mean_nll'], candidate=part['candidate_mean_nll'],
                    reference=ref, tail_loss_fraction=part['tail_loss_fraction'], overall=overall,
                    targets=part['scored_tokens'])
    for name in ('control', 'candidate', 'reference'):
        need(type(evidence[name]) in (int, float) and math.isfinite(evidence[name])
             and evidence[name] > 0, 'invalid positive NLL')
    tail = evidence['tail_loss_fraction']
    need(type(tail) in (int, float) and math.isfinite(tail) and 0 <= tail < .001, 'tail threshold')
    need(evidence['candidate'] / evidence['control'] <= (1.001 if overall else 1.01)
         and evidence['candidate'] / evidence['reference'] <= 1.001, 'parity NLL threshold')
    count = evidence['targets']
    need(type(count) is int and count > 0 and
         (not overall or key['context'] != 512 or count == 49148), 'target count')
    hashes = []
    for report in (candidate, repeat):
        streams = report['streams']
        need(len(streams) == 4 and {v['id'] for v in streams} == set(DOMAINS), 'ambiguous logits')
        mapping = {}
        for stream in streams:
            need(stream['domain'] == DOMAINS[stream['id']], 'wrong stream domain')
            sha = stream['full_logits_sha256']
            need(type(sha) is str and re.fullmatch('[0-9a-f]{64}', sha), 'invalid logit hash')
            mapping[stream['id']] = sha
        hashes.append(hashlib.sha256(''.join(mapping[n] + '\n' for n in sorted(mapping)).encode()).hexdigest()
                      if overall else mapping[next(n for n, d in DOMAINS.items() if d == domain)])
    need(hashes[0] == hashes[1], 'full-logit repeat mismatch')
    evidence.update(logits_sha256=hashes[0], repeated_logits_sha256=hashes[1])
    dispatch = candidate['stream_forward']['head_schedule']['selected_mma']
    need(type(dispatch) is int and dispatch > 0, 'missing actual dispatch')
    return evidence, dispatch


def write_json(path, value):
    with Path(path).open('x') as output:
        json.dump(value, output, indent=2, sort_keys=True, allow_nan=False)
        output.write('\n')


def export(manifest_path, q, bundle, tree, reference, out):
    need(not out.exists() and not out.is_symlink(), 'NEWOUT already exists')
    inputs = Inputs()
    inputs.file(Path(__file__).resolve())
    manifest = inputs.json(manifest_path)
    keys, remaining = admit_keys(manifest)
    ours = manifest['builds']['ours']
    bundled = bind_bundle(inputs, bundle, tree, ours)
    refs, references = bind_reference(inputs, reference, manifest)
    inventory = inputs.sums(q / 'inputs.sha256', q)
    admit_selectors(inputs, q, inventory)
    environment = {}
    for line in inputs.file(q / 'environment.txt').read_text().splitlines():
        name, value = line.split('=', 1)
        need(name not in environment, 'duplicate base environment')
        environment[name] = value
    need(environment == dict(CUDA_VISIBLE_DEVICES='0', MESH_SPECIALIZE_EXECUTION='stream',
                             MESH_SPECIALIZE_STREAM_MAX_ROWS='2048'), 'base environment')
    dispatch_script = inputs.deployed(inventory, EVIDENCE / 'score-dispatch.jq')
    runner = inputs.deployed(inventory, EVIDENCE / 'run-qualification.sh')
    need(runner.parent == dispatch_script.parent, 'runner/dispatch overlay')
    corpus_path = inputs.file(dispatch_script.parent / 'quality-corpus-contract.json')
    corpus = inputs.json(corpus_path)
    need(corpus == inputs.json(EVIDENCE / 'quality-corpus-contract.json'), 'corpus contract')
    control = inputs.json(EVIDENCE / 'exact-control-env.json')
    controls = [p for p in inventory if p.suffix == '.json' and p.stat().st_size <= 32768
                and inputs.json(p) == control]
    need(len(controls) == 1, 'missing/ambiguous control input')
    rows = qualification_rows(inputs, q)
    out.mkdir()
    (out / 'audits').mkdir()
    (out / 'rows').mkdir()
    produced = []
    for kv in ('bf16', 'fp8'):
        for context, stride in WINDOWS:
            reports = {a: check_score(inputs, rows[f'quality/{kv}/{context}/{a}'], kv, context,
                       stride, a, control, corpus, ours, inventory, dispatch_script, controls[0], corpus_path)
                       for a in ARMS[:5]}
            for mode in ('verify', 'decode'):
                candidate, repeat, compare = (('on', 'repeat', 'compare') if mode == 'verify'
                                              else ('on-decode', 'repeat-decode', 'compare-decode'))
                archived = rows[f'quality/{kv}/{context}/{compare}']
                ref = inputs.covered(inventory, references[kv, context, stride])
                directories = [rows[f'quality/{kv}/{context}/{a}'].parent for a in ('off', candidate, repeat)]
                comparator, args = compare_command(inputs, archived, inventory, bundled, directories, ref, mode)
                audit = out / 'audits' / f'{kv}-{context}-{mode}.json'
                argv = [sys.executable, str(comparator), *args, '--output', str(audit)]
                result = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
                write_json(audit.with_suffix('.process.json'), dict(argv=argv, exit_code=result.returncode,
                           stdout=result.stdout, stderr=result.stderr))
                need(result.returncode == 0, 'CPU comparator failed')
                fresh, old = inputs.json(audit), inputs.json(archived)
                need(fresh == old, 'archived comparison differs from CPU audit')
                need(fresh['verdict'] == 'PASS' and fresh['score_record_repeatable'] is True
                     and fresh['gates'] and all(g['status'] == 'PASS' for g in fresh['gates']), 'comparison failed')
                for key in keys:
                    if (key['kv'], key['context'], key['mode']) != (kv, context, mode):
                        continue
                    evidence, dispatch = partition(key, fresh, reports[candidate], reports[repeat])
                    rid = f"quality-nll-{kv}-{context}-{mode}-{key['domain']}"
                    record = out / 'rows' / (rid + '.json')
                    write_json(record, dict(key=key, receipt_id=rid, evidence=evidence,
                        source_sha256=ours['source_tree_sha256'], original_exit_codes=[0] * 4,
                        qualification_ids=[f'quality/{kv}/{context}/{a}' for a in ('off', candidate, repeat, compare)],
                        reference_exit_code=0, artifacts=inputs.refs(),
                        dispatch_field='candidate.stream_forward.head_schedule.selected_mma',
                        authenticity='external review required; hashes are not authentication'))
                    produced.append(dict(schema='ninfer-parity-v2', key=key, receipt_id=rid,
                        source_sha256=ours['source_tree_sha256'], raw_output_sha256=digest(record),
                        exit_code=0, completed=True, dispatch_count=dispatch, evidence=evidence))
    need(len(produced) == 60 and len({r['receipt_id'] for r in produced}) == 60, 'NLL coverage')
    inputs.recheck()
    write_json(out / 'quality-nll.json', produced)
    write_json(out / 'quality-provenance.json', dict(schema='current-nll-quality-provenance-v1',
        coverage='partial60of68', nll_rows=60, required_rows=68, c2_verdict='INCOMPLETE',
        c1_identity_established=False, full_qualification_established=False,
        remaining_required_keys=remaining, quality_sha256=digest(out / 'quality-nll.json'),
        artifacts=inputs.refs(), row_evidence=[dict(path=str(p), sha256=digest(p))
        for p in sorted((out / 'rows').glob('*.json'))], external_review=str(refs['external_review']),
        authenticity='external review; not established by this exporter'))
    print('NLL_ROWS_EXPORTED=60 coverage=partial60of68 C2=INCOMPLETE')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'qualification_root', 'current_bundle', 'source_tree', 'reference_provenance', 'newout'):
        parser.add_argument(name, type=absolute)
    a = parser.parse_args()
    try:
        export(a.manifest, a.qualification_root, a.current_bundle, a.source_tree, a.reference_provenance, a.newout)
    except (ValueError, KeyError, TypeError, IndexError, OSError, tarfile.TarError, subprocess.SubprocessError) as error:
        parser.exit(1, f'NLL_EXPORT_REJECTED: {error}\n')


if __name__ == '__main__':
    main()
