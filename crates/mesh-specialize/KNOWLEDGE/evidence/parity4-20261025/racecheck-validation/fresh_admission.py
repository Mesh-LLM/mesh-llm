#!/usr/bin/env python3
"""Explicit retained-native admission; no collection, legacy reuse or runner unblock."""
import importlib.util
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

spec = importlib.util.spec_from_file_location('fresh_admission_inventory', Path(__file__).with_name('fresh_family_inventory.py'))
fi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fi)
c, reuse = fi.c, fi.reuse
spec = importlib.util.spec_from_file_location('racecheck_coherent_product', Path(__file__).with_name('coherent_product.py'))
coherent = importlib.util.module_from_spec(spec); spec.loader.exec_module(coherent)
POLICY = 'ordinary-exact-default-v1'
RULE = 'all-launched-full-v1'
REQUEST_FIELDS = ('schema', 'collection', 'input_digest_manifest', 'config', 'manifest', 'families',
                  'review', 'product_identity', 'product_source_archive', 'product_build_receipt', 'current')
SOURCE_FIELDS = ('schema', 'base_revision', 'source_revision', 'dirty_selected_bytes', 'selected_listing_sha256',
                 'source_tree_sha256', 'source_archive_sha256', 'historical_v7_v8_build_claim')
BUILD_FIELDS = ('executable_sha256', 'ptx_sha256', 'ptx_input', 'freeze_checksum_receipt_sha256',
                'product_root', 'build_target_directory', 'host_build', 'ptx_build', 'external_gaps')


def absolute(value):
    c.text(value, 'absolute path')
    p = Path(value)
    c.require(p.is_absolute() and str(p) == value and '..' not in p.parts and p.resolve() == p, 'canonical absolute path required')
    return p


class Inputs:
    def __init__(self):
        self.refs = {}
        self.blobs = {}
        self.product_rechecks = []

    def ref(self, path):
        path = absolute(str(path))
        c.require(path.is_file() and not path.is_symlink(), 'missing regular input: ' + str(path))
        row = dict(path=str(path), sha256=reuse.file_hash(path))
        c.require(str(path) not in self.refs or self.refs[str(path)] == row, 'input changed: ' + str(path))
        self.refs[str(path)] = row
        return row

    def artifact(self, value, nonempty=False):
        c.obj(value, ('path', 'sha256'), 'absolute artifact')
        path = absolute(value['path'])
        c.require(self.ref(path) == value, 'artifact hash mismatch: ' + str(path))
        c.require(not nonempty or path.stat().st_size > 0, 'empty review evidence: ' + str(path))
        return path

    def load(self, path):
        self.ref(path)
        return c.load(path)

    def nested(self, value, base):
        if type(value) is dict:
            if set(value) == {'path', 'bytes', 'sha256'}:
                self.blob(value)
            elif set(value) == {'path', 'sha256'}:
                path = Path(c.text(value['path'], 'nested path'))
                path = path if path.is_absolute() else base / path
                c.require(self.ref(path)['sha256'] == value['sha256'], 'nested artifact mismatch')
            else:
                for child in value.values(): self.nested(child, base)
        elif type(value) is list:
            for child in value: self.nested(child, base)

    def blob(self, value):
        path = absolute(value['path'])
        c.require(self.blobs.setdefault(str(path), dict(value)) == value, 'snapshot descriptor changed')
        manifest = self.ref(path)
        c.number(value['bytes'], 'snapshot bytes')
        c.require(path.name == manifest['sha256'] + '-manifest.json' and
                  path.stat().st_size <= 1024 * 1024 and path.stat().st_mode & 0o222 == 0,
                  'snapshot manifest metadata')
        chunks = self.load(path)
        c.require(type(chunks) is list, 'snapshot chunk manifest')
        total = 0
        aggregate = hashlib.sha256()
        for index, chunk in enumerate(chunks):
            c.obj(chunk, ('bytes', 'sha256'), 'snapshot chunk')
            size = c.number(chunk['bytes'], 'snapshot chunk bytes', 1)
            c.require(size <= 512 * 1024 and (index + 1 == len(chunks) or size == 512 * 1024),
                      'snapshot chunk extent')
            c.require(type(chunk['sha256']) is str and re.fullmatch('[0-9a-f]{64}', chunk['sha256']),
                      'snapshot chunk digest syntax')
            part = path.parent / (chunk['sha256'] + '-chunk')
            self.artifact(dict(path=str(part), sha256=chunk['sha256']))
            c.require(part.stat().st_size == size and part.stat().st_mode & 0o222 == 0,
                      'snapshot chunk metadata')
            aggregate.update(part.read_bytes())
            total += size
        c.require(total == value['bytes'] and aggregate.hexdigest() == value['sha256'],
                  'snapshot aggregate mismatch')

    def recheck(self):
        for row in list(self.refs.values()): self.artifact(row)
        for blob in list(self.blobs.values()): self.blob(blob)
        for check in self.product_rechecks: check()


def gpu_identity(path):
    root = ET.parse(path).getroot()
    devices = root.findall('gpu')
    c.require(len(devices) == 1, 'GPU count')
    value = dict(device=devices[0].findtext('uuid'), architecture=devices[0].findtext('product_architecture'),
                 driver=root.findtext('driver_version'), cuda=root.findtext('cuda_version'))
    for field in value.values(): c.text(field, 'GPU identity')
    return value


def product_binding(request, current, tracked):
    identity_path = tracked.artifact(request['product_identity'])
    identity = tracked.load(identity_path)
    if type(identity) is dict and identity.get('schema') == coherent.SCHEMA:
        tracked.ref(Path(coherent.__file__).resolve())
        return coherent.bind(request, current, tracked, c, absolute)
    # freeze-current-product::build merges these into product/build-identity.json.
    # source-identity.json alone has SOURCE_FIELDS only and is NOT a build receipt.
    c.obj(identity, SOURCE_FIELDS + BUILD_FIELDS, 'merged product build identity')
    c.require(identity['schema'] == 'new-current-product-source-v1', 'product identity schema')
    source = tracked.artifact(request['product_source_archive'])
    receipt = tracked.artifact(request['product_build_receipt'])
    c.require(identity['historical_v7_v8_build_claim'] is False and identity['source_revision'] == identity['base_revision'] and
              type(identity['base_revision']) is str and re.fullmatch('[0-9a-f]{40}', identity['base_revision']), 'product revision/claim')
    c.require(identity['source_archive_sha256'] == reuse.file_hash(source) and
              identity['executable_sha256'] == current['inputs']['xtask']['sha256'] and
              identity['ptx_sha256'] == current['inputs']['ptx']['sha256'], 'product source/executable/PTX mismatch')
    for name in ('source_tree_sha256', 'selected_listing_sha256', 'freeze_checksum_receipt_sha256'):
        c.require(type(identity[name]) is str and re.fullmatch('[0-9a-f]{64}', identity[name]), 'product source digest')
    c.require(type(identity['dirty_selected_bytes']) is bool and identity['host_build'] == 'just specialize-tools-build' and
              identity['ptx_build'] == 'NOT_RUN: supplied existing PTX', 'product build contract')
    c.unique_strings(identity['external_gaps'], 'product external gaps')
    for name in ('ptx_input', 'build_target_directory'): absolute(identity[name])
    listed = {}
    for line in receipt.read_text().splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        c.require(match is not None and match[2] not in listed, 'product checksum syntax/duplicate')
        path = tracked.artifact(dict(path=match[2], sha256=match[1])); listed[str(path)] = match[1]
    for value in (request['product_identity'], request['product_source_archive'],
                  current['inputs']['xtask'], current['inputs']['ptx']):
        c.require(listed.get(value['path']) == value['sha256'], 'product checksum missing required binding')
    c.require(identity['product_root'] == str(identity_path.parent) and receipt.parent == identity_path.parent,
              'product output root mismatch')
    statuses = {}
    for name in ('build', 'postcheck', 'wrapper'):
        path = identity_path.parent.parent / (name + '.exit'); statuses[name] = tracked.ref(path)
        c.require(path.read_text().strip() == '0', 'product native/wrapper/postcheck exit')
        c.require(listed.get(str(path)) == statuses[name]['sha256'], 'product checksum missing original status')
    return dict(identity=request['product_identity'], source_archive=request['product_source_archive'],
                build_receipt=request['product_build_receipt'], statuses=statuses, external_gaps=identity['external_gaps'])


def validate(request_path):
    tracked = Inputs(); request_path = absolute(str(request_path)); request = tracked.load(request_path)
    c.obj(request, REQUEST_FIELDS, 'fresh admission request')
    c.require(request['schema'] == 'fresh-default-racecheck-admission-request-v1', 'request schema')
    root = absolute(request['collection']); digest = tracked.artifact(request['input_digest_manifest'])
    current = c.obj(request['current'], ('inputs', 'tools', 'gpu_identity', 'kv', 'graph', 'case',
                                       'selectors', 'ordinary_verify_policy_expectation'), 'current')
    c.obj(current['inputs'], ('xtask', 'ptx', 'model', 'prompt'), 'current inputs')
    c.obj(current['tools'], ('sanitizer', 'profiler', 'disassembler', 'replay'), 'current tools')
    c.require(current['selectors'] == {} and current['ordinary_verify_policy_expectation'] == POLICY, 'current policy/selectors')
    for value in (*current['inputs'].values(), *current['tools'].values()): tracked.artifact(value)
    current_gpu = gpu_identity(tracked.artifact(current['gpu_identity']))
    # Freeze the collection XML BEFORE parsing, not later through its inventory.
    collection_gpu = root / 'gpu-identity.log'; tracked.ref(collection_gpu)
    collected_gpu = gpu_identity(collection_gpu)
    for phase in ('before', 'after'):
        path = root / ('comfy-' + phase + '.txt'); tracked.ref(path)
        c.require(path.read_bytes() == b'false\n', 'Comfy must be false before and after collection')
    paths = {name: tracked.artifact(request[name]) for name in ('config', 'manifest', 'families', 'review')}
    config, manifest, families, review = (tracked.load(paths[n]) for n in ('config', 'manifest', 'families', 'review'))
    c.config(config, paths['config'].parent)
    c.require(config['ordinary_verify_policy_expectation'] == POLICY and config['selectors'] == {} and
              config['environment']['canonical_target'] == 'off', 'config default policy')
    c.require(all(config[key] == current[key] for key in ('kv', 'graph', 'case', 'selectors', 'inputs')), 'current case/input binding')
    c.require(all(config['tools'][n]['binary'] == current['tools'][n] for n in current['tools']), 'current tool binding')
    c.require(config['gpu'] == current_gpu == collected_gpu, 'current/collection GPU mismatch')
    c.require(manifest.get('schema') == 'racecheck-coverage-v2' and manifest.get('obligation_rule') == RULE,
              'fresh admission requires all-launched v2')
    c.require(manifest.get('config') == config and families.get('config') == config, 'sidecar config copies differ')
    for name in ('config', 'manifest', 'families'): tracked.nested(tracked.load(paths[name]), paths[name].parent)
    c.obj(review, ('schema', 'decision', 'reviewer', 'bindings', 'derivers', 'evidence', 'limitations'), 'independent review')
    c.require(review['schema'] == 'fresh-default-racecheck-review-v1' and review['decision'] == 'approve-all-launched-full-v1', 'independent review decision')
    c.text(review['reviewer'], 'reviewer')
    bindings = c.obj(review['bindings'], ('collection_checksums', 'input_digest_manifest', 'config', 'manifest', 'families',
                                        'product_identity', 'product_source_archive', 'product_build_receipt'), 'review bindings')
    expected = {n: request[n] for n in bindings if n != 'collection_checksums'}
    expected['collection_checksums'] = tracked.ref(root / 'SHA256SUMS')
    c.require(bindings == expected, 'review bindings differ from request')
    derivers = review['derivers']
    required_derivers = {'admission', 'checker', 'reuse', 'family_inventory', 'collector_script',
                         'collector_support', 'supervisor', 'runner', 'product_builder'}
    c.require(type(derivers) is dict and set(derivers) >= required_derivers, 'review derivation tools')
    for name, value in derivers.items(): c.text(name, 'deriver name'); tracked.artifact(value, nonempty=True)
    for name, path in dict(admission=Path(__file__).resolve(), checker=Path(c.__file__).resolve(),
                          reuse=Path(reuse.__file__).resolve(), family_inventory=Path(fi.__file__).resolve()).items():
        c.require(derivers[name] == tracked.ref(path), 'reviewed validator code mismatch')
    identity = tracked.load(tracked.artifact(request['product_identity']))
    if type(identity) is dict and identity.get('schema') == 'coherent-separate-product-v1':
        c.require(derivers.get('coherent_product') == tracked.ref(Path(coherent.__file__).resolve()),
                  'reviewed coherent product code mismatch')
    c.obj(review['evidence'], ('trace_global_ordinal_alignment', 'driver_image_binding', 'sanitizer_support'), 'review evidence')
    for value in review['evidence'].values(): tracked.artifact(value, nonempty=True)
    c.unique_strings(review['limitations'], 'review limitations')
    product = product_binding(request, current, tracked)
    collection = fi.inventory(root, digest)
    c.require(collection['case'] == current['case'], 'collected/current case differs')
    roles = collection['collector_input_roles']
    for name, role in dict(collector_script='script', collector_support='collector', supervisor='supervisor', runner='runner').items():
        c.require(derivers[name] == roles[role], 'reviewed collection source mismatch')
    for key in ('xtask', 'ptx', 'model', 'prompt'):
        c.require(roles[key] == current['inputs'][key], 'collected/current product input differs')
    for key in ('sanitizer', 'replay'): c.require(roles[key] == current['tools'][key], 'collected/current tool differs')
    for row in collection['read_inputs']: tracked.artifact(row)
    observations = {f['tag']: f for f in collection['observations']}; original = families.get('families')
    c.require(type(original) is list and len(original) == len(observations) and
              {f['tag'] for f in original} == set(observations), 'reviewed/collected family set')
    statuses = {}
    for family in original:
        tag = family['tag']; observed = observations[tag]
        c.require(all(family[k] == observed[k] for k in ('tag', 'filter', 'skip', 'count', 'observed')), 'reviewed/raw family observation mismatch')
        for key, path in dict(receipt=root / ('out-' + tag) / 'case-0000.json', log=root / (tag + '.log'),
                              race_command=root / (tag + '.command'), coverage_command=root / (tag + '.coverage.command'),
                              raw_dump=root / (tag + '.dump')).items():
            c.require(family[key] == tracked.ref(path), 'reviewed/original artifact differs: ' + key)
        statuses[tag] = {name: tracked.ref(root / (name + '.exit')) for name in
                         (tag, tag + '.coverage', tag + '-replay', tag + '.coverage-replay')}
        for folder in ('out-', 'cov-'):
            path = root / (folder + tag) / 'case-0000.json'; tracked.nested(tracked.load(path), path.parent)
        coverage = root / ('cov-' + tag) / 'case-0000.json'
        c.receipt(coverage, tracked.ref(coverage)['sha256'], config['case'], c.prompt_ids(Path(current['inputs']['prompt']['path'])),
                  current['tools']['replay'], request_path.parent, POLICY)
    verdict = c.validate(paths['config'], paths['manifest'], paths['families'])
    c.require(verdict.get('passed') is True and verdict.get('obligation_rule') == RULE and
              verdict.get('obligation_coverage') == 'full-launches' and verdict.get('isa_proof') is False, 'coverage obligation verdict')
    tracked.recheck()
    c.require(fi.inventory(root, digest) == collection, 'collection changed during admission')
    tracked.recheck()
    return dict(schema='fresh-default-racecheck-admission-v1', validation_exit_code=0,
        evidence_origin='precollected-native', execution_in_this_run=False,
        replay_executed_in_this_validation=True, coverage=verdict, product_binding=product,
        original_statuses=statuses, collector_status=tracked.ref(root / 'collector-status.txt'),
        review=request['review'], request=tracked.ref(request_path),
        artifacts=sorted(tracked.refs.values(), key=lambda r: r['path']), limitations=[
            'external expected review/product digests are parent trust inputs, not automatic authentication',
            'nonempty review documents are hash-bound, not machine proof of trace/ordinal, driver-image or tool support',
            'one retained partition only; no native collection executed here, no full406 or universal safety claim'])


def main(argv):
    if len(argv) != 3: return 2
    try:
        request, output = absolute(argv[1]), absolute(argv[2])
        c.require(not output.exists() and not output.is_symlink() and output.parent.is_dir(), 'new output required')
        raw = c.load(request); c.obj(raw, REQUEST_FIELDS, 'fresh admission request'); root = absolute(raw['collection'])
        c.require(not output.is_relative_to(root) and output != request, 'output overlaps immutable inputs')
        def paths(value):
            if type(value) is dict:
                if set(value) in ({'path', 'sha256'}, {'path', 'bytes', 'sha256'}): yield absolute(value['path'])
                for item in value.values(): yield from paths(item)
            elif type(value) is list:
                for item in value: yield from paths(item)
        c.require(output not in set(paths(raw)), 'output is an input')
        try:
            result = validate(request); rc = 0
        except (c.Invalid, OSError, ValueError, TypeError, KeyError, AttributeError, ET.ParseError,
                subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            result = dict(schema='fresh-default-racecheck-admission-v1', validation_exit_code=1,
                          evidence_origin='precollected-native', execution_in_this_run=False, error=str(exc)); rc = 1
        with output.open('x') as f: json.dump(result, f, indent=2); f.write('\n')
        return rc
    except (c.Invalid, OSError, ValueError, TypeError, KeyError, ET.ParseError,
            subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        print('fresh admission refused: ' + str(exc), file=sys.stderr); return 2


if __name__ == '__main__': sys.exit(main(sys.argv))
