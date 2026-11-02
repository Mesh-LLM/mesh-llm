#!/usr/bin/env python3
"""Admit reviewed selector-bound precollection, never collect or synthesize evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import sys
import subprocess
import xml.etree.ElementTree as ET

spec = importlib.util.spec_from_file_location('racecheck_checker', Path(__file__).with_name('check.py'))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def strict_log(path):
    text = Path(path).read_text()
    race = re.findall(r'(?m)^=========\s+RACECHECK SUMMARY:\s*(\d[\d,]*) hazards displayed \((\d[\d,]*) errors, (\d[\d,]*) warnings\)\s*$', text)
    errors = re.findall(r'(?m)^=========\s+ERROR SUMMARY:\s*(\d[\d,]*) errors\b[^\n]*$', text)
    c.require(len(re.findall(r'(?m)^=========\s+RACECHECK SUMMARY:', text)) == len(race) == 1, 'race summary missing/duplicate/malformed')
    c.require(len(re.findall(r'RACECHECK SUMMARY:', text)) == 1, 'unparsed race summary')
    c.require(len(re.findall(r'ERROR SUMMARY:', text)) == len(errors), 'unparsed error summary')
    c.require(all(int(n.replace(',', '')) == 0 for n in race[0]), 'race summary nonzero')
    c.require(len(re.findall(r'(?m)^=========\s+ERROR SUMMARY:', text)) == len(errors) and len(errors) <= 1 and all(int(n.replace(',', '')) == 0 for n in errors), 'error summary invalid')
    c.require(not re.search(r'(?im)^=========\s+(?:ERROR\b(?! SUMMARY)|WARNING\b|FATAL\b|Invalid\b|Misaligned\b|Uninitialized\b)', text), 'explicit diagnostic')



def raw_observed(path):
    found = {}; ordinal = None; active = False
    for line in Path(path).read_text().splitlines():
        launch = re.match(r'^=========\s+Launch #(\d+)\b(.*)$', line)
        if launch:
            c.require(not active, 'instrumented launch missing kernel record')
            ordinal = int(launch.group(1)); active = 'filtered' not in launch.group(2).lower()
            continue
        kernel = re.match(r'^=========\s+Kernel:\s+(\S+)', line)
        if kernel and active:
            c.require(ordinal is not None and ordinal > 0, 'invalid raw launch ordinal')
            found.setdefault(kernel.group(1), []).append(ordinal)
            active = False
    c.require(not active and bool(found), 'incomplete raw dump or no instrumented launches')
    return found


def command(path, tool, family, config, sanitizer, xtask, model, prompt, ptx, config_dir):
    text = Path(path).read_text()
    c.require('\n' not in text.rstrip('\n') and "$'" not in text and '\x00' not in text and '\r' not in text and not re.search(r'(?<!\\)[$`]', text), 'unsupported command quoting')
    argv = shlex.split(text)
    c.require(argv and argv.pop(0) == 'env', 'command requires explicit env')
    env = {}
    while argv and '=' in argv[0] and not argv[0].startswith('/'):
        key, value = argv.pop(0).split('=', 1)
        c.require(key not in env, 'duplicate command environment')
        env[key] = value
    expected_env = dict(config['selectors'], CUDA_VISIBLE_DEVICES='0',
        MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048',
        MESH_SPECIALIZE_KV_DTYPE=config['kv'], MESH_SPECIALIZE_DECODE_GRAPH=config['graph'],
        MESH_SPECIALIZE_VERIFY_GRAPH=config['graph'], MESH_SPECIALIZE_CANONICAL_TARGET=config['environment']['canonical_target'])
    c.require(env == expected_env, 'command environment mismatch')
    c.require(bool(argv) and Path(argv[0]).is_absolute(), 'sanitizer must be absolute')
    window = []
    if family['count'] is not None:
        if family['skip']: window += ['--launch-skip', str(family['skip'])]
        window += ['--launch-count', str(family['count'])]
    options = [str(sanitizer), '--tool', tool, '--kernel-name', 'kns=' + family['filter'], *window]
    if tool == 'racecheck': options += ['--error-exitcode', '3']
    else: options += ['--dump-kernel-launches', '--print-limit', '0', '--show-backtrace', 'no', '--log-file']
    c.require(argv[:len(options)] == options, 'sanitizer command mismatch')
    argv = argv[len(options):]
    if tool == 'memcheck':
        c.require(bool(argv) and Path(argv[0]).is_absolute() and Path(argv.pop(0)).resolve() == c.artifact(family['raw_dump'], config_dir).resolve(), 'coverage dump path mismatch')
    prefix = [str(xtask), 'specialize', 'qwen-prefill-boundary-check', '--artifact', str(model),
              '--tokens', '@' + str(prompt), '--ptx', str(ptx), '--device', '0', '--cases']
    c.require(argv[:len(prefix)] == prefix and len(argv) == len(prefix) + 3 and argv[-2] == '--output', 'native command mismatch')
    casepath = Path(argv[len(prefix)])
    c.require(casepath.is_absolute() and c.load(casepath) == [config['case']], 'command case mismatch')
    output = Path(argv[-1])
    c.require(output.is_absolute(), 'native output path')
    if tool == 'racecheck':
        c.require(output.resolve() == c.artifact(family['receipt'], config_dir).resolve().parent, 'native receipt output mismatch')
    return casepath


def validate(args):
    (reuse, config_path, manifest_path, receipts_path, cases, selectors, xtask, ptx, model, prompt,
     sanitizer, profiler, disassembler, replay, identity, families_path, canonical, kv, graph) = args
    c.require(all(Path(path).is_absolute() for path in (reuse, config_path, manifest_path, receipts_path, cases, selectors, identity, families_path)), 'reuse inputs must be absolute')
    reuse = Path(reuse).resolve(); config_path = Path(config_path).resolve(); receipts_path = Path(receipts_path).resolve()
    validator_hash = file_hash(Path(__file__))
    checker_hash = file_hash(Path(c.__file__))
    root = c.load(reuse / 'reuse.json')
    c.obj(root, ('schema', 'config', 'manifest', 'receipts', 'families'), 'reuse')
    c.require(root['schema'] == 'racecheck-selector-reuse-v1', 'reuse schema')
    frozen_roots = []
    for key, actual in [('config', config_path), ('manifest', Path(manifest_path)), ('receipts', receipts_path)]:
        bound = c.artifact(root[key], reuse)
        c.require(Path(actual).is_absolute() and file_hash(bound) == file_hash(actual), 'sidecar bytes mismatch: ' + key)
        frozen_roots.append(bound)
    c.require(c.load(manifest_path).get('schema') != 'racecheck-coverage-v2',
              'all-launched v2 reuse unsupported; fresh reviewed admission required')
    config = c.load(config_path)
    c.require(config.get('ordinary_verify_policy_expectation') is None,
              'ordinary verify policy reuse unsupported; fresh sidecars required')
    c.config(config, config_path.parent)
    c.require(config['kv'] == kv and config['graph'] == graph and c.load(cases) == [config['case']], 'case or partition mismatch')
    selected = c.load(selectors)
    c.require(type(selected) is dict and selected and config['selectors'] == selected, 'selectors mismatch or empty')
    for name, value in selected.items():
        c.require(re.fullmatch(r'MESH_SPECIALIZE_[A-Z0-9_]+', name) is not None and value in ('on', 'off'), 'invalid selector')
    required = {'MESH_SPECIALIZE_GDN_CANONICAL_INPUT', 'MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT', 'MESH_SPECIALIZE_GDN_VERIFY_MLP', 'MESH_SPECIALIZE_GDN_VERIFY_ATTENTION'}
    c.require(set(selected) <= required | {'MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED'}, 'unapproved selector')
    present = required.intersection(selected)
    c.require(not present or (present == required and all(selected[k] == 'on' for k in required) and canonical == 'off'), 'partial or incoherent canonical selectors')
    c.require(config['environment'] == dict(execution='stream', stream_max_rows=2048, canonical_target=canonical, decode_graph=graph, verify_graph=graph), 'environment mismatch')
    current_inputs = dict(xtask=xtask, ptx=ptx, model=model, prompt=prompt)
    current_tools = dict(sanitizer=sanitizer, profiler=profiler, disassembler=disassembler, replay=replay)
    for key, path in current_inputs.items():
        c.require(Path(path).is_absolute() and file_hash(path) == config['inputs'][key]['sha256'], 'current input mismatch: ' + key)
    for key, path in current_tools.items():
        c.require(bool(path) and Path(path).is_absolute() and file_hash(path) == config['tools'][key]['binary']['sha256'], 'current tool mismatch: ' + key)
    identity_bytes = Path(identity).read_bytes()
    identity_hash = hashlib.sha256(identity_bytes).hexdigest()
    tree = ET.fromstring(identity_bytes); gpu = tree.findall('gpu')
    c.require(len(gpu) == 1, 'GPU count')
    actual_gpu = dict(device=gpu[0].findtext('uuid'), architecture=gpu[0].findtext('product_architecture'), driver=tree.findtext('driver_version'), cuda=tree.findtext('cuda_version'))
    c.require(actual_gpu == config['gpu'], 'GPU identity mismatch')
    proof = c.load(receipts_path); c.require(type(proof) is dict and proof.get('config') == config, 'receipt config mismatch')
    c.require(type(root['families']) is list and bool(root['families']), 'empty reuse families')
    rows = {}
    for row in root['families']:
        c.obj(row, ('tag', 'race_status', 'coverage_status', 'environment', 'review'), 'reuse family')
        tag = c.text(row['tag'], 'tag'); c.require(tag not in rows, 'duplicate reuse tag'); rows[tag] = row
    source = {}
    for family in proof['families']:
        tag = family['tag']; c.require(tag not in source, 'duplicate receipt tag'); source[tag] = family
    expected_tags = []
    windows = {}
    for line in Path(families_path).read_text().splitlines():
        parts = line.split(':'); c.require(1 <= len(parts) <= 3 and re.fullmatch(r'[A-Za-z0-9_.-]+', parts[0]) is not None, 'invalid family list')
        if len(parts) > 1: c.require(all(re.fullmatch(r'[0-9]+', x) for x in parts[1:]) and int(parts[-1]) > 0, 'invalid family window')
        tag = parts[0] if len(parts) == 1 else parts[0] + ('-c' + parts[1] if len(parts) == 2 else '-s' + parts[1] + '-c' + parts[2])
        expected_tags.append(tag)
        windows[tag] = (parts[0], 0 if len(parts) < 3 else int(parts[1]), None if len(parts) == 1 else int(parts[-1]))
    c.require(len(expected_tags) == len(set(expected_tags)) and set(expected_tags) == set(rows) == set(source), 'family tag set mismatch')
    c.require(len(proof['families']) == len(source), 'receipt family count mismatch')
    frozen = {}
    validated = {}
    def freeze(path):
        path = Path(path).resolve(); frozen[str(path)] = file_hash(path); return path
    for path in (reuse / 'reuse.json', config_path, manifest_path, receipts_path, cases, selectors, families_path, *frozen_roots, *current_inputs.values(), *current_tools.values()): freeze(path)
    for tag in expected_tags:
        family = source[tag]; row = rows[tag]
        suffix = family['filter'] if family['count'] is None else family['filter'] + (('-c' + str(family['count'])) if family['skip'] == 0 else ('-s' + str(family['skip']) + '-c' + str(family['count'])))
        c.require(tag == suffix and windows[tag] == (family['filter'], family['skip'], family['count']), 'family filter/window mismatch')
        for key in ('race_exit', 'coverage_exit'):
            c.require(type(family.get(key)) is int and family[key] == 0, 'original family exit mismatch')
        for name in ('race_status', 'coverage_status'):
            path = c.artifact(row[name], reuse); freeze(path); c.require(path.read_text() in ('0', '0\n'), 'original status nonzero or malformed')
        envpath = c.artifact(row['environment'], reuse); freeze(envpath)
        review = c.artifact(row['review'], reuse); freeze(review)
        c.require(bool(review.read_text().strip()), 'empty independent review')
        env = dict(selected, CUDA_VISIBLE_DEVICES='0', MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048', MESH_SPECIALIZE_KV_DTYPE=kv, MESH_SPECIALIZE_DECODE_GRAPH=graph, MESH_SPECIALIZE_VERIFY_GRAPH=graph, MESH_SPECIALIZE_CANONICAL_TARGET=canonical)
        c.require(c.load(envpath) == env, 'recorded family environment mismatch')
        refs = {'receipt': reuse / ('out-' + tag) / 'case-0000.json', 'log': reuse / (tag + '.log'), 'race_command': reuse / (tag + '.command'), 'coverage_command': reuse / (tag + '.coverage.command'), 'raw_dump': reuse / (tag + '.dump')}
        for key, copy in refs.items():
            original = c.artifact(family[key], receipts_path.parent); freeze(original); freeze(copy)
            c.require(file_hash(copy) == family[key]['sha256'], 'reuse copy mismatch: ' + key)
        validated[tag] = {key: family[key]['sha256'] for key in refs}
        coverage = freeze(reuse / (tag + '.coverage'))
        validated[tag]['coverage'] = file_hash(coverage)
        expected_counts = {name: len(ids) for name, ids in family['observed'].items()}
        actual_counts = {}
        for line in coverage.read_text().splitlines():
            parts = line.split(); c.require(len(parts) == 2 and parts[0] not in actual_counts and re.fullmatch(r'[0-9]+', parts[1]) and int(parts[1]) > 0, 'bad coverage counts')
            actual_counts[parts[0]] = int(parts[1])
        c.require(actual_counts == expected_counts, 'coverage count mismatch')
        c.require(raw_observed(refs['raw_dump']) == family['observed'], 'raw dump transcription mismatch')
        strict_log(refs['log'])
        for tool, key in [('racecheck', 'race_command'), ('memcheck', 'coverage_command')]:
            casepath = command(refs[key], tool, family, config, sanitizer, xtask, model, prompt, ptx, receipts_path.parent)
            freeze(casepath)
    # Freeze all checker-consumed references, including trace/SASS and native sidecars.
    for doc, base in ((config, config_path.parent), (c.load(manifest_path), Path(manifest_path).resolve().parent), (proof, receipts_path.parent)):
        def freeze_refs(value):
            if isinstance(value, dict):
                if set(value) == {'path', 'sha256'}: freeze(c.artifact(value, base))
                else:
                    for child in value.values(): freeze_refs(child)
            elif isinstance(value, list):
                for child in value: freeze_refs(child)
        freeze_refs(doc)
    verdict = c.validate(config_path, manifest_path, receipts_path)
    # Replay once more from the exact copied receipt that the runner will consume.
    prompt_ids = c.prompt_ids(Path(prompt))
    for tag in expected_tags:
        copied = reuse / ('out-' + tag) / 'case-0000.json'
        c.receipt(copied, source[tag]['receipt']['sha256'], config['case'], prompt_ids, config['tools']['replay']['binary'], config_path.parent)
    c.require(verdict.get('passed') is True and verdict.get('schema') == 'racecheck-validation-v1', 'coverage checker failed')
    for path, digest in frozen.items(): c.require(file_hash(path) == digest, 'proof changed during validation: ' + path)
    c.require(file_hash(identity) == identity_hash, 'GPU identity observation changed during validation')
    c.require(file_hash(Path(__file__)) == validator_hash and file_hash(Path(c.__file__)) == checker_hash, 'validator code changed during admission')
    return {"families": validated, "artifacts": frozen, "gpu": actual_gpu,
            "validator_sha256": validator_hash, "checker_sha256": checker_hash}


def main():
    if len(sys.argv) != 21:
        print('usage: reuse.py REUSE CONFIG MANIFEST RECEIPTS CASES SELECTORS X PTX MODEL PROMPT SANITIZER PROFILER DISASSEMBLER REPLAY GPU_XML FAMILIES CANONICAL KV GRAPH OUTPUT', file=sys.stderr)
        return 2
    try:
        result = validate(sys.argv[1:20])
        with Path(sys.argv[20]).open('x') as output:
            json.dump(result, output, sort_keys=True)
            output.write('\n')
    except (c.Invalid, OSError, ValueError, TypeError, KeyError, AttributeError, ET.ParseError, subprocess.TimeoutExpired) as exc:
        print('selector-bound reuse rejected: ' + str(exc), file=sys.stderr)
        return 1
    print('selector-bound reuse admission succeeded; generic coverage admission still required')
    return 0


if __name__ == '__main__':
    sys.exit(main())
