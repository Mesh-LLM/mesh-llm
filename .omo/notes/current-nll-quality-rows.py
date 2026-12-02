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

Alternatively keep CURRENT_BUNDLE as the actual host product directory and pass
--current-attestation AUTH --current-attestation-sha256 SHA --current-ptx PTX.
AUTH is an externally authenticated current-nll-inputs-v1 object with exact
fields schema, manifest, host_attestation, host_checker, host_producer,
ptx_builder, ptx_closure, ptx_inventory, external_review, quality_rows,
quality_summary, quality_inputs. Every field except schema is {path:absolute,
sha256:hex}. Checker/builder refs name the unchanged reviewed sibling scripts.
The host sidecar must be current-policy-input-attestation-v2 with all eleven
original gates; its checker returns current-parity-attestation-binding-v2.
The independent PTX build retains its closed compiler receipt, commands/statuses
and source/external BEFORE/AFTER inventories. AUTH/review authenticate these
links and original quality receipts, not native quality outcomes. No legacy
metadata is synthesized. Current scoring requires the runner's frozen ordinary
default expectation and exact four-OFF controls; selectors remain empty.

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
import importlib.util
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025'
COMPARATOR = ROOT / 'crates/mesh-specialize/validation/scripts/compare_scores.py'
WINDOWS = ((512, 256), (4096, 2048), (8192, 4096))
ARMS = ('off', 'on', 'repeat', 'on-decode', 'repeat-decode', 'compare', 'compare-decode')
DOMAINS = dict(zip(('wikitext-00', 'pg19-00', 'zhwiki-00', 'ninfer-00'),
                   ('english_reference', 'english_long_form', 'chinese_reference', 'ninfer_code')))
RUST_ROOTS = ('crates/mesh-specialize/src', 'crates/mesh-specialize/reference', 'tools/xtask/src')
POLICY_KEYS = ('MESH_SPECIALIZE_GDN_CANONICAL_INPUT', 'MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT',
               'MESH_SPECIALIZE_GDN_VERIFY_MLP', 'MESH_SPECIALIZE_GDN_VERIFY_ATTENTION')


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


def current_helpers(inputs, auth):
    here = Path(__file__).resolve().parent
    for key, name in (('host_checker', 'current-parity-attestation-check.py'),
                      ('host_producer', 'policy-current-input-attestation.py'),
                      ('ptx_builder', 'build-attention-coefficient-ptx.sh')):
        need(inputs.ref(auth[key]) == here / name, 'wrong current checker path')
    spec = importlib.util.spec_from_file_location('nll_current_host', here / 'current-parity-attestation-check.py')
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    script = here / 'build-attention-coefficient-ptx.sh'
    text = inputs.file(script).read_text()
    marker = "<<'PYBUILD'\n"
    need(text.count(marker) == 1, 'PTX checker boundary')
    code, end, _ = text.split(marker, 1)[1].partition('\nPYBUILD\n')
    need(end, 'PTX checker end')
    builder = {'__name__': 'nll_current_ptx_checker'}
    exec(compile(code, str(script), 'exec'), builder)
    return checker, builder


def bind_current_ptx(inputs, auth, ptx, tree, host, ours, builder):
    closure_path = inputs.ref(auth['ptx_closure'])
    root = closure_path.parent
    need(closure_path == root / 'compiler-input-closure.json' and ptx == root / 'probes.ptx',
         'actual PTX build paths')
    index = inputs.ref(auth['ptx_inventory'])
    need(index == root / 'SHA256SUMS', 'PTX inventory path')
    inventory = inputs.sums(index, root)
    actual = {p for p in root.rglob('*') if p.is_file() and p != index
              and p.relative_to(root).parts[0] not in builder['OWNED_CACHES'] | {'src'}}
    need(set(inventory) == actual, 'complete PTX receipt inventory')
    def read(name):
        return inputs.json(inputs.covered(inventory, root / name))
    closure, build = read('compiler-input-closure.json'), read('manifest.json')
    need(closure['schema'] == 'coherent-coefficient-resolved-inputs-v1'
         and closure['closed'] is True and closure['historical_claim'] is False
         and closure['qualified'] is False, 'closed current PTX scope')
    need(build['schema'] == 'attention-coefficient-ptx-build-v2'
         and build['qualified'] is False and build['historical_exit_claim'] is False
         and build['candidate_only'] is True and build['failure'] is None
         and build['resolved_input_closure_complete'] is True
         and build['resolved_input_closure_sha256'] == digest(closure_path)
         and all(type(build[k]) is int and build[k] == 0
                 for k in ('original_exit', 'postcheck_exit', 'final_exit')), 'original PTX build')
    need(build['source_archive'] == host['archive']
         and closure['source_archive_sha256'] == host['archive']['sha256'], 'same actual source archive')
    for phase in ('wrapper-original', 'postcheck', 'wrapper'):
        need(inputs.covered(inventory, root / (phase + '.exit')).read_bytes() == b'0\n', 'PTX original status')
    signal = root / 'wrapper.signal'
    need(not signal.exists() and not signal.is_symlink(), 'PTX wrapper signal')
    commands = read('commands.json')
    need(type(commands) is list and commands, 'original PTX commands')
    seen = set()
    for row in commands:
        phase = row['phase']
        need(type(phase) is str and re.fullmatch('[A-Za-z0-9_-]+', phase)
             and phase not in seen and type(row['original_exit']) is int
             and row['original_exit'] == 0, 'original PTX command status')
        seen.add(phase)
        need(read(phase + '.argv.json') == row['argv'], 'original PTX argv')
        inputs.covered(inventory, root / (phase + '.log'))
        need(inputs.covered(inventory, root / (phase + '.exit')).read_bytes() == b'0\n', 'PTX command exit')
    sources = read('source-members.before.json')
    external = read('external-inputs.before.json')
    need(sources == read('source-members.after.json')
         and external == read('external-inputs.after.json'), 'PTX before/after drift')
    need(sources == builder['source_inventory'](root / 'src')
         and sources == builder['source_inventory'](tree), 'complete host/PTX source binding')
    for row in sources:
        if row['kind'] == 'file':
            inputs.file(root / 'src' / row['path'], row['sha256'])
    for row in external:
        need(builder['file_record'](Path(row['path'])) == row, 'PTX external input changed')
        inputs.file(row['path'], row['sha256'])
    raw = inputs.covered(inventory, root / 'raw-compiler.ptx')
    need(digest(raw) == build['raw_ptx_sha256'] == build['expected_raw_sha256']
         == closure['raw_ptx_sha256'] == closure['expected_raw_sha256'], 'raw PTX identity')
    need(digest(ptx) == ours['ptx_sha256'] == build['transformed_ptx_sha256']
         == build['expected_ptx_sha256'] == closure['transformed_ptx_sha256']
         == closure['expected_ptx_sha256'], 'transformed PTX identity')
    # Reuse the reviewed depfile/admitted-before algorithm with independently
    # authenticated identities; none of the builder's tool execution runs.
    builder.update(SOURCE_SHA=host['archive']['sha256'], RAW_SHA=digest(raw),
                   PTX_SHA=ours['ptx_sha256'], TC=Path(closure['toolchain']))
    need(builder['compiler_input_closure'](root, sources, external) == closure, 'actual compiler closure')
    for row in closure['depfiles']:
        inputs.file(row['path'], row['sha256'])


def bind_current(inputs, auth_path, expected, bundle, tree, ptx, manifest_path, ours):
    need(type(expected) is str and re.fullmatch('[0-9a-f]{64}', expected), 'current admission SHA256 required')
    auth = inputs.json(inputs.file(auth_path, expected))
    fields(auth, ('schema', 'manifest', 'host_attestation', 'host_checker', 'host_producer',
                  'ptx_builder', 'ptx_closure', 'ptx_inventory', 'external_review',
                  'quality_rows', 'quality_summary', 'quality_inputs'))
    need(auth['schema'] == 'current-nll-inputs-v1', 'current NLL admission version')
    need(inputs.ref(auth['manifest']) == manifest_path.resolve(strict=True), 'current manifest path')
    need(inputs.ref(auth['external_review']).read_text().strip(), 'empty current external review')
    checker, builder = current_helpers(inputs, auth)
    sidecar = inputs.ref(auth['host_attestation'])
    binding = checker.check(sidecar, auth['host_attestation']['sha256'], bundle, tree, ptx)
    need(binding['schema'] == 'current-parity-attestation-binding-v2', 'current host binding version')
    for key, value in (('source_revision', binding['source_revision']),
                       ('source_tree_sha256', binding['source_tree_sha256']),
                       ('executable_sha256', binding['host']['sha256']),
                       ('ptx_sha256', binding['ptx']['sha256']),
                       ('build_receipt_sha256', binding['product_manifest']['sha256'])):
        need(ours[key] == value, 'current build mismatch: ' + key)
    host = inputs.json(sidecar)
    for row in host['inputs']:
        inputs.file(row['path'], row['sha256'])
    names = {row['path'] for row in host['source_members']}
    need(source_digest(tree, names) == ours['source_tree_sha256'], 'current Rust listing digest')
    bind_current_ptx(inputs, auth, ptx, tree, host, ours, builder)
    comparator = inputs.file(COMPARATOR)
    inputs.file(tree / COMPARATOR.relative_to(ROOT), digest(comparator))
    return comparator, dict(host=binding, closure=auth['ptx_closure'], inventory=auth['ptx_inventory'])


def admit_current_run(inputs, auth_path, q):
    auth = inputs.json(auth_path)
    for key, name in (('quality_rows', 'rows.jsonl'), ('quality_summary', 'qualification.json'),
                      ('quality_inputs', 'inputs.sha256')):
        need(inputs.ref(auth[key]) == q / name, 'current quality receipt path')
    summary = inputs.json(q / 'qualification.json')
    need(summary['schema'] == 'parity4-qualification-v1'
         and type(summary['runner_exit_code']) is int and summary['runner_exit_code'] == 0
         and summary['evidence_and_inventory_valid'] is True, 'original qualification batch status')
    wanted = {f'quality/{kv}/{c}/{a}' for kv in ('bf16', 'fp8') for c, _ in WINDOWS for a in ARMS}
    original = [parse(line) for line in inputs.file(q / 'rows.jsonl').read_text().splitlines()]
    recorded = [row for row in summary['rows'] if row['id'] in wanted]
    contributing = [row for row in original if row['id'] in wanted]
    need(len(recorded) == len(contributing) == len(wanted)
         and sorted(recorded, key=lambda r: r['id']) == sorted(contributing, key=lambda r: r['id']),
         'original qualification quality row join')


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
                ours, inventory, dispatch_script, control_path, corpus_path,
                current=None):
    argv = command(Path(str(report.parent) + '.command'))
    environment = {}
    if current and arm == 'off':
        prefix = ['env', *(key + '=off' for key in POLICY_KEYS), 'env']
        need(argv[:len(prefix)] == prefix, 'original four-OFF control wrapper')
        argv = argv[len(prefix):]
        environment.update(dict.fromkeys(POLICY_KEYS, 'off'))
    else:
        need(argv and argv.pop(0) == 'env', 'original env scorer command')
    while argv and '=' in argv[0]:
        name, value = argv.pop(0).split('=', 1)
        need(name not in environment or environment[name] == value, 'conflicting command environment')
        environment[name] = value
    mode = 'decode' if arm == 'off' or arm.endswith('-decode') else 'verify'
    expected = dict(control[kv]) if arm == 'off' else {}
    if current and arm == 'off':
        need(all(key not in control[kv] for key in POLICY_KEYS), 'control selector mix')
        expected.update(dict.fromkeys(POLICY_KEYS, 'off'))
    expected.update(MESH_SPECIALIZE_SPECULATION='off', MESH_SPECIALIZE_SCORE_MODE=mode,
                    MESH_SPECIALIZE_SCORE_LOGITS_HASH='on')
    need(environment == expected, 'command target/control selectors')
    need(len(argv) == 17 and argv[1:3] == ['specialize', 'qwen-model-score'], 'scorer command')
    inputs.file(inputs.covered(inventory, argv[0]), ours['executable_sha256'])
    flags = ('--artifact', '--streams', '--context', '--stride', '--ptx', '--device', '--output')
    need(tuple(argv[3::2]) == flags, 'score flags')
    args = dict(zip(flags, argv[4::2]))
    if current:
        need(argv[0] == current['host']['host']['path']
             and args['--ptx'] == current['host']['ptx']['path'], 'actual current scoring paths')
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
    if current:
        source = value['model_source']
        need(source['source_sha256'] == ours['model_sha256'] and source['source_dirty'] is False,
             'actual scorer model source')
        if arm == 'off':
            need(value['stream_forward']['gdn_fusion_schedule']['canonical_input']['ordinary_verify_policy']
                 == dict(schema='ordinary-verify-policy-v1', selection='diagnostic',
                         source='explicit-selectors', effective=dict.fromkeys(('input', 'output', 'mlp', 'attention'), False)),
                 'four-OFF control policy')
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
    policy_args = (['--arg', 'ordinary_verify_policy_expectation', 'ordinary-exact-default-v1']
                   if current and arm != 'off' else [])
    result = subprocess.run(['jq', '-e', *policy_args, '--arg', 'arm', arm, '--arg', 'kv', kv,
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


def export(manifest_path, q, bundle, tree, reference, out, current_attestation=None,
           current_attestation_sha256=None, current_ptx=None):
    need(not out.exists() and not out.is_symlink(), 'NEWOUT already exists')
    inputs = Inputs()
    inputs.file(Path(__file__).resolve())
    manifest = inputs.json(manifest_path)
    keys, remaining = admit_keys(manifest)
    ours = manifest['builds']['ours']
    options = (current_attestation, current_attestation_sha256, current_ptx)
    need(all(v is None for v in options) or all(v is not None for v in options),
         'current admission requires attestation, SHA256 and PTX together')
    current = None
    if current_attestation is not None:
        bundled, current = bind_current(inputs, current_attestation, current_attestation_sha256,
                                        bundle, tree, current_ptx, manifest_path, ours)
    else:
        bundled = bind_bundle(inputs, bundle, tree, ours)
    refs, references = bind_reference(inputs, reference, manifest)
    inventory = inputs.sums(q / 'inputs.sha256', q)
    admit_selectors(inputs, q, inventory)
    if current:
        admit_current_run(inputs, current_attestation, q)
        policy = inputs.covered(inventory, q / 'ordinary-verify-policy-expectation.json')
        need(inputs.json(policy) == dict(schema='ordinary-verify-policy-expectation-v1',
             expectation='ordinary-exact-default-v1'), 'frozen ordinary-default expectation')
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
                       stride, a, control, corpus, ours, inventory, dispatch_script, controls[0], corpus_path, current)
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
    if current:
        _, after = bind_current(inputs, current_attestation, current_attestation_sha256,
                                bundle, tree, current_ptx, manifest_path, ours)
        need(after == current, 'current admission changed during export')
        write_json(out / 'current-input-binding.json', current)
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


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'qualification_root', 'current_bundle', 'source_tree', 'reference_provenance', 'newout'):
        parser.add_argument(name, type=absolute)
    parser.add_argument('--current-attestation', type=absolute)
    parser.add_argument('--current-attestation-sha256')
    parser.add_argument('--current-ptx', type=absolute)
    a = parser.parse_args(argv)
    options = (a.current_attestation, a.current_attestation_sha256, a.current_ptx)
    if any(v is not None for v in options):
        if not all(v is not None for v in options) or not re.fullmatch('[0-9a-f]{64}', a.current_attestation_sha256):
            parser.error('current admission requires an absolute attestation, lowercase SHA256 and absolute PTX')
    return parser, a


def main():
    parser, a = arguments()
    try:
        export(a.manifest, a.qualification_root, a.current_bundle, a.source_tree, a.reference_provenance, a.newout,
               a.current_attestation, a.current_attestation_sha256, a.current_ptx)
    except (ValueError, KeyError, TypeError, IndexError, OSError, tarfile.TarError, subprocess.SubprocessError) as error:
        parser.exit(1, f'NLL_EXPORT_REJECTED: {error}\n')


if __name__ == '__main__':
    main()
