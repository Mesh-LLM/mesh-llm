#!/usr/bin/env python3
"""Self-contained CPU fixtures, never authentic model-quality evidence.

The full fixture uses the actual unchanged jq dispatch program and comparator.
Only corpus IDs/hashes/data are synthetic and explicit, in an isolated reviewed
fixture contract directory. No verdicts or exporter functions are mocked.
Build and reference binaries are inert bytes and are never executed. 512-window
fixtures contain all 49148 binary score records; hard links bound disk usage.
Run: python3 .omo/notes/current-nll-quality-rows-test.py
"""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('nll', Path(__file__).with_name('current-nll-quality-rows.py'))
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
REAL_EVIDENCE = e.EVIDENCE


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())
    return path


def js(path, value):
    return put(path, json.dumps(value, sort_keys=True) + '\n')


def ref(path):
    return dict(path=str(path), sha256=e.digest(path))


def sums(path, files):
    return put(path, ''.join(f'{e.digest(p)}  {p}\n' for p in files))


def archive(path, tree):
    with tarfile.open(path, 'w') as output:
        for file in sorted(tree.rglob('*')):
            if file.is_file():
                output.add(file, arcname=file.relative_to(tree).as_posix(), recursive=False)
    return path


def schedule(kv, off):
    n = 0 if off else 1
    return dict(kv_dtype=kv, fp8_decode_schedule=dict(selected_baseline=1-n, selected_a16=n, selected_vector16=0),
        fp8_prefill_schedule=dict(profile_compatible=not off, selected_ninfer=n),
        fp8_residual_schedule=dict(selected_fused=n), nvfp4_swiglu_schedule=dict(selected_a16=n),
        nvfp4_down_decode=dict(selected_a16_add=n), head_schedule=dict(selected_mma=n),
        gdn_fusion_schedule=dict(selected_norm_gating=n, selected_conv=n, verify_fused_rows_enabled=False),
        norm_kernel=dict(schedule='legacy' if off else 'v2'), decode_norm=dict(schedule='legacy'),
        prefill_small_kernels=dict(enabled=False, fp8_quantize=dict(mode='Exact')),
        prefill_residual_norm=dict(enabled=False, arithmetic='exact'),
        verify_schedule=dict(handles_resolved=not off, selected_fp8_w16s1=n, selected_nvfp4_swiglu=n,
            epilogues={k: dict(dispatches=n) for k in ('down_add', 'down_v2', 'fp8_swiglu')},
            fp8_pair=dict(launches=n)), split_attention=None, staged_attention=None, prompt_attention=None,
        kv_fp8_direct=None if off else dict(kv_fp8_grouped=dict(dispatch_count=1), kv_fp8_verify_v2=dict(dispatch_count=1)),
        kv_fp8_direct_launches=n if kv == 'fp8' else 0,
        kv_fp8_encode_launches=1 if off and kv == 'fp8' else 0,
        kv_fp8_decode_launches=1 if off and kv == 'fp8' else 0)


class FullFixture:
    def __init__(self, root):
        self.root = root
        self.q, self.bundle, self.tree = [root / n for n in ('qualification', 'bundle', 'source')]
        self.q.mkdir()
        self.bundle.mkdir()
        self.contract = root / 'reviewed-fixture-contract'
        self.overlay = root / 'deployed-overlay'
        for directory in (self.contract, self.overlay):
            for name in ('score-dispatch.jq', 'run-qualification.sh', 'exact-control-env.json'):
                put(directory / name, (REAL_EVIDENCE / name).read_bytes())
        self.control = e.parse((REAL_EVIDENCE / 'exact-control-env.json').read_text())
        self.control_path = js(root / 'control.json', self.control)
        tokens = list(range(12288))
        token_hash = hashlib.sha256(b''.join(t.to_bytes(4, 'little') for t in tokens)).hexdigest()
        corpus = dict(corpus_id='synthetic-cpu-fixture-not-quality-evidence', streams=[
            dict(id=n, domain=d, tokens=12288, sha256_le_u32=token_hash) for n, d in e.DOMAINS.items()])
        for directory in (self.contract, self.overlay):
            js(directory / 'quality-corpus-contract.json', corpus)
        self.streams = js(root / 'streams.json', dict(corpus_id=corpus['corpus_id'], streams=[
            dict(id=n, domain=d, tokens=tokens) for n, d in e.DOMAINS.items()]))
        self.model = put(root / 'model.fixture', 'inert model bytes, not a ninfer artifact')
        self.tokenizer = put(root / 'tokenizer.fixture', 'synthetic tokenizer bytes')
        self.comparator = put(self.tree / e.COMPARATOR.relative_to(e.ROOT), e.COMPARATOR.read_bytes())
        for name in e.RUST_ROOTS:
            put(self.tree / name / 'fixture.rs', '// inert fixture source\n')
        source_input = put(self.tree / 'just/specialize.just', '# fixture build input\n')
        revision = 'a' * 40
        source_archive = archive(root / f'final-tree-{revision[:10]}.tar', self.tree)
        names = {p.relative_to(self.tree).as_posix() for p in self.tree.rglob('*') if p.is_file()}
        build_script = put(root / 'build.sh', '# fixture only, never executed\n')
        put(self.bundle / 'xtask', 'inert fixture executable, never run')
        put(self.bundle / 'probes.ptx', 'inert fixture ptx')
        put(self.bundle / 'compare_scores.py', e.COMPARATOR.read_bytes())
        put(self.bundle / 'SOURCE_REVISION', revision + '\n')
        sums(self.bundle / 'build-inputs.sha256', [source_archive, build_script])
        sums(self.bundle / 'source-inputs.sha256', [source_input])
        sums(self.bundle / 'SHA256SUMS', sorted(self.bundle.iterdir()))
        ours = dict(source_revision=revision, source_tree_sha256=e.source_digest(self.tree, names),
            build_receipt_sha256=e.digest(self.bundle / 'SHA256SUMS'),
            executable_sha256=e.digest(self.bundle / 'xtask'), ptx_sha256=e.digest(self.bundle / 'probes.ptx'),
            model_sha256=e.digest(self.model), tokenizer_sha256=e.digest(self.tokenizer),
            gpu_uuid='GPU-synthetic-cpu-fixture', driver='13040')
        ni = root / 'ninfer-source'
        ni_source = put(ni / 'src/source.cpp', '// synthetic reference source\n')
        ni_archive = archive(root / 'ninfer-source.tar', ni)
        scorer = put(ni / 'build/rtx5090-dev/apps/ninfer-perplexity', 'inert reference scorer')
        engine = put(ni / 'build/rtx5090-dev/src/runtime/libninfer_engine.a', 'inert reference library')
        ni_sums = sums(root / 'reference-build.sha256', [scorer, engine])
        ninfer = dict(ours, source_revision='b' * 40, source_tree_sha256=e.digest(ni_archive),
                      build_receipt_sha256=e.digest(ni_sums), ptx_sha256=e.digest(engine))
        self.manifest = js(root / 'manifest.json', dict(schema='ninfer-parity-v2',
            builds=dict(ours=ours, ninfer=ninfer), required_quality=e.expected_keys() + e.remaining_keys()))
        evidence = dict(source_root=str(ni), driver_api='13040', source_archive=ref(ni_archive),
            build_receipt=ref(ni_sums), scorer=ref(scorer), engine=ref(engine), model=ref(self.model),
            tokenizer=ref(self.tokenizer), corpus=ref(self.streams),
            gpu_evidence=ref(put(root / 'gpu.fixture', 'synthetic device evidence, NOT an observation')),
            external_review=ref(put(root / 'review.fixture', 'synthetic fixture review, NOT authentic evidence')),
            reports=[])
        self.reference_value = dict(schema='ninfer-parity-reference-contract-v2', status='INCOMPLETE',
            reference_head=ninfer['source_revision'], model_sha256=ours['model_sha256'],
            source_hashes={'src/source.cpp': e.digest(ni_source)}, observed_binary_hashes={
                p.relative_to(ni).as_posix(): e.digest(p) for p in (scorer, engine)},
            observed_environment=dict(gpu_uuid=ours['gpu_uuid'], driver='display-version-fixture'),
            nll_evidence=evidence)
        original_inputs = sums(root / 'reference-inputs.sha256', [scorer, self.model, self.streams])
        self.rows = []
        self.inventory_files = [self.bundle / 'xtask', self.bundle / 'probes.ptx', self.model,
            self.control_path, self.streams, self.comparator, self.overlay / 'score-dispatch.jq',
            self.overlay / 'run-qualification.sh', self.control_path]  # actual duplicate CONTROL
        put(self.q / 'environment.txt', 'CUDA_VISIBLE_DEVICES=0\nMESH_SPECIALIZE_EXECUTION=stream\n'
            'MESH_SPECIALIZE_STREAM_MAX_ROWS=2048\n')
        self.selectors(True)
        record = struct.Struct('<Iff64I64f')
        # One binary per scored-count, linked into every arm/stream; targets match windows.
        for kv in ('bf16', 'fp8'):
            for context, stride in e.WINDOWS:
                windows = []
                target = 1
                limit = 12288 if context == 512 else 3
                while target < limit:
                    end = min(limit, context if target == 1 else target + stride)
                    begin = max(0, end - context)
                    first = target - 1 - begin
                    count = end - target
                    windows.append(dict(index=len(windows), input_begin=begin, input_end=end,
                        target_begin=target, target_end=end, scored_tokens=count, mean_nll=1.,
                        prefill_context_rows=dict(begin=0, end=first+1),
                        prefill_scored_input_rows=dict(begin=first, end=first+1),
                        decode_scored_hidden_rows=dict(begin=1, end=count),
                        decode_input_rows=dict(begin=first+1, end=first+count)))
                    target = end
                targets = [t for w in windows for t in range(w['target_begin'], w['target_end'])]
                raw = b''.join(record.pack(t, -1., 0., *range(64), *([-5.] * 64)) for t in targets)
                binary = root / f'records-{context}.bin'
                if not binary.exists():
                    put(binary, raw)
                streams = [dict(id=n, domain=d, input_tokens=12288, input_tokens_sha256=token_hash,
                    scored_tokens=len(targets), records=n + '.scores.bin', windows=copy.deepcopy(windows),
                    full_logits_sha256=hashlib.sha256(n.encode()).hexdigest(), mean_nll=1.)
                    for n, d in e.DOMAINS.items()]
                ref_dir = root / 'references' / f'ppl-{kv}-c{context}-s{stride}'
                reference = js(ref_dir / 'report.json', dict(execution=dict(context_tokens=context,
                    stride_tokens=stride, kv_dtype=kv), streams=streams,
                    overall=dict(mean_nll=1., scored_tokens=4*len(targets))))
                original_command = put(ref_dir / 'original.command', shlex.join([str(scorer), str(self.model),
                    '--corpus', str(self.streams), '--context', str(context), '--stride', str(stride),
                    '--kv-dtype', kv, '--device', '0', '--output', str(ref_dir)]) + '\n')
                evidence['reports'].append(dict(kv=kv, context=context, stride=stride,
                    report=ref(reference), command=ref(original_command),
                    log=ref(put(ref_dir / 'original.log', 'synthetic reference process fixture\n')),
                    exit_code=ref(put(ref_dir / 'original.exit', '0\n')), inputs=ref(original_inputs)))
                self.inventory_files.append(reference)
                directories = {}
                for arm in e.ARMS[:5]:
                    off = arm == 'off'
                    mode = 'decode' if off or arm.endswith('-decode') else 'verify'
                    directory = self.q / f'quality__{kv}__{context}__{arm}'
                    directory.mkdir()
                    directories[arm] = directory
                    for stream in streams:
                        (directory / stream['records']).hardlink_to(binary)
                    env = dict(self.control[kv]) if off else {}
                    # Deliberate duplicate SCORE_MODE matches the actual runner command.
                    assignments = [f'{k}={v}' for k, v in env.items()]
                    extra = dict(MESH_SPECIALIZE_SPECULATION='off', MESH_SPECIALIZE_SCORE_MODE=mode,
                                 MESH_SPECIALIZE_SCORE_LOGITS_HASH='on')
                    assignments += [f'{k}={v}' for k, v in extra.items()]
                    env.update(extra)
                    effective = dict(MESH_SPECIALIZE_EXECUTION='stream', MESH_SPECIALIZE_STREAM_MAX_ROWS='2048',
                                     MESH_SPECIALIZE_KV_DTYPE=kv)
                    effective.update(env)
                    report = js(directory / 'manifest.json', dict(all_passed=True, execution='stream',
                        score_mode=mode, forward_rows=512, context_tokens=context, stride_tokens=stride,
                        corpus_id=corpus['corpus_id'], environment=effective,
                        profiles=dict(fp8='exact-a8-v1' if off else 'native-fp8-prefill-v1',
                                      nvfp4='nvfp4-native-prefill-integer-decode-v1', attention='bf16-fp64-v1'),
                        artifact_sha256=ours['model_sha256'], ptx_sha256=ours['ptx_sha256'],
                        identity=dict(fixture=True), full_logit_hash=dict(enabled=True),
                        streams=streams, overall=dict(mean_nll=1.), stream_forward=schedule(kv, off)))
                    argv = ['env', *assignments, str(self.bundle / 'xtask'), 'specialize', 'qwen-model-score',
                        '--artifact', str(self.model), '--streams', str(self.streams), '--context', str(context),
                        '--stride', str(stride), '--ptx', str(self.bundle / 'probes.ptx'), '--device', '0',
                        '--output', str(directory)]
                    self.record(f'quality/{kv}/{context}/{arm}', report, argv)
                for mode in ('verify', 'decode'):
                    on, repeat, arm = ('on', 'repeat', 'compare') if mode == 'verify' else (
                        'on-decode', 'repeat-decode', 'compare-decode')
                    dest = self.q / f'quality__{kv}__{context}__{arm}.json'
                    argv = ['python3', str(self.comparator), '--control', str(directories['off']),
                        '--candidate', str(directories[on]), '--repeat', str(directories[repeat]),
                        '--ninfer', str(reference)]
                    if mode == 'decode':
                        argv.append('--decode-only')
                    argv += ['--output', str(dest)]
                    result = subprocess.run([sys.executable, *argv[1:]], capture_output=True, text=True, timeout=1800)
                    if result.returncode != 0:
                        raise AssertionError(result.stdout + result.stderr)
                    self.record(f'quality/{kv}/{context}/{arm}', dest, argv)
        self.reference = js(root / 'reference-provenance.json', self.reference_value)
        self.refresh()

    def selectors(self, explicit):
        js(self.q / 'candidate-selectors.json', {})
        p = dict(schema='parity4-candidate-selectors-v1', selectors={}, source='absent', input_sha256='')
        if explicit:
            original = put(self.root / 'explicit-empty.json', ' { }\n')
            put(self.q / 'candidate-selectors.input.json', original.read_bytes())
            p.update(source=str(original), input_sha256=e.digest(original))
        js(self.q / 'candidate-selector-provenance.json', p)

    def record(self, row_id, report, argv):
        stem = self.q / row_id.replace('/', '__')
        put(Path(str(stem) + '.command'), shlex.join(argv) + '\n')
        put(Path(str(stem) + '.log'), 'synthetic CPU fixture process receipt\n')
        sums(Path(str(stem) + '.sha256'), [Path(str(stem) + s) for s in ('.log', '.command')])
        self.rows.append(dict(id=row_id, passed=True, exit_code=0, report=str(report), report_sha256=e.digest(report)))

    def refresh(self):
        js_lines = []
        for row in self.rows:
            row['report_sha256'] = e.digest(row['report'])
            js_lines.append(json.dumps(row) + '\n')
            stem = self.q / row['id'].replace('/', '__')
            sums(Path(str(stem) + '.sha256'), [Path(str(stem) + s) for s in ('.log', '.command')])
        put(self.q / 'rows.jsonl', ''.join(js_lines))
        extra = [self.q / n for n in ('candidate-selectors.json', 'candidate-selector-provenance.json')]
        if e.parse((self.q / 'candidate-selector-provenance.json').read_text())['source'] != 'absent':
            extra.append(self.q / 'candidate-selectors.input.json')
        sums(self.q / 'inputs.sha256', self.inventory_files + extra)

    def run(self, out):
        e.export(self.manifest, self.q, self.bundle, self.tree, self.reference, out)


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.f = FullFixture(Path(cls.temp.name).resolve())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.previous = e.EVIDENCE
        e.EVIDENCE = self.f.contract

    def tearDown(self):
        e.EVIDENCE = self.previous

    def test_full_export_42_to_60_actual_jq_comparator_and_binds(self):
        f = self.f
        self.assertEqual(42, len(f.rows))
        self.assertFalse((f.q / 'qualification.json').exists())
        out = f.root / 'positive-output'
        f.run(out)
        rows = e.parse((out / 'quality-nll.json').read_text())
        provenance = e.parse((out / 'quality-provenance.json').read_text())
        self.assertEqual({e.key_id(k) for k in e.expected_keys()}, {e.key_id(r['key']) for r in rows})
        self.assertEqual(60, len(rows))
        self.assertEqual('partial60of68', provenance['coverage'])
        self.assertEqual('INCOMPLETE', provenance['c2_verdict'])
        self.assertFalse(provenance['c1_identity_established'])
        self.assertFalse(provenance['full_qualification_established'])
        self.assertEqual(8, len(provenance['remaining_required_keys']))
        self.assertEqual(12, len(list((out / 'audits').glob('*.process.json'))))
        for row in rows:
            evidence = out / 'rows' / (row['receipt_id'] + '.json')
            self.assertEqual(e.digest(evidence), row['raw_output_sha256'])
            self.assertEqual((1., 1., 1.), tuple(row['evidence'][n] for n in ('control', 'candidate', 'reference')))
            self.assertTrue(row['completed'])
            self.assertEqual(0, row['exit_code'])

    def test_selector_absent_and_explicit_and_optin_rejection(self):
        f = self.f
        original = (f.q / 'candidate-selector-provenance.json').read_bytes()
        try:
            for explicit in (False, True):
                f.selectors(explicit)
                f.refresh()
                inputs = e.Inputs()
                e.admit_selectors(inputs, f.q, inputs.sums(f.q / 'inputs.sha256', f.q))
            js(f.q / 'candidate-selectors.json', {'MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED': 'on'})
            f.refresh()
            inputs = e.Inputs()
            with self.assertRaisesRegex(ValueError, 'selectors must be empty'):
                e.admit_selectors(inputs, f.q, inputs.sums(f.q / 'inputs.sha256', f.q))
        finally:
            f.selectors(True)
            put(f.q / 'candidate-selector-provenance.json', original)
            f.refresh()

    def test_full_export_strict_mutations(self):
        f = self.f
        report = f.q / 'quality__bf16__512__off/manifest.json'
        cmd = f.q / 'quality__bf16__512__off.command'
        paths = [f.manifest, f.reference, report, cmd, f.q / 'candidate-selectors.input.json',
                 f.tree / e.RUST_ROOTS[0] / 'fixture.rs']
        saved = {p: p.read_bytes() for p in paths}
        saved_rows = copy.deepcopy(f.rows)
        mutations = ('nonzero', 'missing-quality-row', 'remaining-key', 'reference-original-exit',
                     'reference-unknown', 'source', 'schedule', 'canonical', 'command', 'selector-hash',
                     'conflicting-checksum')
        for mutation in mutations:
            try:
                if mutation == 'nonzero':
                    f.rows[0]['exit_code'] = 1
                elif mutation == 'missing-quality-row':
                    f.rows.pop()
                elif mutation == 'remaining-key':
                    value = e.parse(f.manifest.read_text())
                    value['required_quality'][-1]['case'] = 'different-contract'
                    js(f.manifest, value)
                elif mutation in ('reference-original-exit', 'reference-unknown'):
                    value = e.parse(f.reference.read_text())
                    entry = value['nll_evidence']['reports'][0]
                    if mutation == 'reference-original-exit':
                        del entry['exit_code']  # actual historical producer lacks this capture
                    else:
                        entry['invented'] = True
                    js(f.reference, value)
                elif mutation == 'source':
                    put(paths[-1], '// changed source\n')
                elif mutation in ('schedule', 'canonical'):
                    value = e.parse(report.read_text())
                    if mutation == 'schedule':
                        value['stream_forward']['fp8_decode_schedule']['selected_baseline'] = 0
                    else:
                        value['environment']['MESH_SPECIALIZE_CANONICAL_TARGET'] = 'on'
                    js(report, value)
                elif mutation == 'command':
                    put(cmd, cmd.read_text().replace('--context 512', '--context 4096'))
                elif mutation == 'selector-hash':
                    put(f.q / 'candidate-selectors.input.json', '{"changed":true}\n')
                f.refresh()
                if mutation == 'conflicting-checksum':
                    inv = f.q / 'inputs.sha256'
                    put(inv, inv.read_text() + f"{'0'*64}  {f.control_path}\n")
                with self.subTest(mutation=mutation), self.assertRaises((ValueError, KeyError)):
                    f.run(f.root / ('negative-' + mutation))
            finally:
                for path, data in saved.items():
                    put(path, data)
                f.rows = copy.deepcopy(saved_rows)
                f.refresh()

    def test_duplicate_inventory_exact_keys_json_and_partition_negatives(self):
        f = self.f
        inventory = e.Inputs().sums(f.q / 'inputs.sha256', f.q)
        self.assertIn(f.control_path, inventory)  # full fixture repeats CONTROL identically
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '{} {}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                e.parse(text)
        manifest = e.parse(f.manifest.read_text())
        manifest['required_quality'][0]['case'] = 'historical'
        with self.assertRaisesRegex(ValueError, '60-key'):
            e.admit_keys(manifest)
        key = next(k for k in e.expected_keys() if k['context'] == 512 and k['domain'] == 'overall')
        comparison = e.parse((f.q / 'quality__bf16__512__compare.json').read_text())
        a = e.parse((f.q / 'quality__bf16__512__on/manifest.json').read_text())
        b = copy.deepcopy(a)
        for mutation in ('margin', 'tail', 'count', 'repeat', 'reference', 'dispatch'):
            v, left, right = copy.deepcopy(comparison), copy.deepcopy(a), copy.deepcopy(b)
            if mutation == 'margin':
                v['overall']['candidate_mean_nll'] = 1.002
            elif mutation == 'tail':
                v['overall']['tail_loss_fraction'] = .001
            elif mutation == 'count':
                v['overall']['scored_tokens'] = 49147
            elif mutation == 'repeat':
                right['streams'][0]['full_logits_sha256'] = 'f' * 64
            elif mutation == 'reference':
                v['ninfer']['candidate']['status'] = 'INVALID'
            else:
                left['stream_forward']['head_schedule']['selected_mma'] = 0
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                e.partition(key, v, left, right)


class CurrentFixture(FullFixture):
    def __init__(self, root):
        super().__init__(root)
        old_tree, old_bundle = self.tree, self.bundle
        build = root / 'host-build'
        build.mkdir()
        old_tree.rename(build / 'src')
        self.tree = build / 'src'
        self.bundle = build / 'product'; self.bundle.mkdir()
        self.comparator = self.tree / e.COMPARATOR.relative_to(e.ROOT)
        put(self.bundle / 'xtask', b'inert separate coherent host fixture')
        put(self.tree / 'crates/mesh-specialize/kernels/nvptx/probes.rs', b'// inert device fixture\n')
        notes = Path(__file__).resolve().parent
        self.auth_value = dict(schema='current-nll-inputs-v1', **{
            key: ref(notes / name) for key, name in (
                ('host_checker', 'current-parity-attestation-check.py'),
                ('host_producer', 'policy-current-input-attestation.py'),
                ('ptx_builder', 'build-attention-coefficient-ptx.sh'))})
        checker, builder = e.current_helpers(e.Inputs(), self.auth_value)
        source_archive = root / 'current-source.tar'
        with tarfile.open(source_archive, 'w') as packed:
            packed.add(self.tree, arcname='.')
        files, _ = checker.a.tree(self.tree)
        listing = ''.join(f'{e.digest(self.tree / n)}  ./{n}\n' for n in sorted(files))
        for name in ('source-before.sha256', 'source-after.sha256'):
            put(build / name, listing)
        sums(build / 'archive-before.sha256', [source_archive])
        sums(self.bundle / 'SHA256SUMS', [self.bundle / 'xtask', build / 'source-after.sha256',
                                        build / 'archive-before.sha256'])
        for phase in checker.a.STATUSES:
            put(build / (phase + '.exit'), '0\n')
        (root / 'evidence').mkdir()
        sidecar = root / 'evidence/current-host.json'
        checker.a.attest(build, e.digest(source_archive), e.digest(self.bundle / 'xtask'), sidecar)
        device = root / 'ptx-build'; device.mkdir()
        shutil.copytree(self.tree, device / 'src')
        self.ptx = put(device / 'probes.ptx', b'inert closed PTX fixture')
        raw = put(device / 'raw-compiler.ptx', b'inert raw PTX fixture')
        sources = builder['source_inventory'](device / 'src')
        external = [builder['file_record'](put(root / 'external-input.fixture', b'closed external fixture'))]
        for suffix in ('before', 'after'):
            js(device / f'source-members.{suffix}.json', sources)
            js(device / f'external-inputs.{suffix}.json', external)
        js(device / 'environment.allowlist.json', {'fixture_only': 'not native evidence'})
        names = ('nvptx64-nvidia-cuda/release/mesh_specialize_nvptx.d',
                 'nvptx64-nvidia-cuda/release/build/mesh-specialize-nvptx/id/out/mesh_specialize_nvptx.d',
                 'nvptx64-nvidia-cuda/release/build/core/id/out/core.d',
                 'nvptx64-nvidia-cuda/release/build/compiler_builtins/id/out/compiler_builtins.d',
                 'release/build/compiler_builtins/id/out/build_script_build.d')
        for name in names:
            path = device / 'target' / name
            dependency = ('probes.rs' if '/mesh-specialize-nvptx/' in name else
                          str(device / 'src/crates/mesh-specialize/kernels/nvptx/probes.rs'))
            put(path, f'{path}: {dependency} {external[0]["path"]}\n')
        builder.update(SOURCE_SHA=e.digest(source_archive), RAW_SHA=e.digest(raw), PTX_SHA=e.digest(self.ptx))
        closure = js(device / 'compiler-input-closure.json', builder['compiler_input_closure'](device, sources, external))
        for phase in ('wrapper-original', 'postcheck', 'wrapper', 'build'):
            put(device / (phase + '.exit'), '0\n')
        js(device / 'build.argv.json', ['inert-fixture-command-never-executed'])
        put(device / 'build.log', 'fixture only, not a real build\n')
        js(device / 'commands.json', [dict(phase='build', argv=['inert-fixture-command-never-executed'], original_exit=0)])
        js(device / 'manifest.json', dict(schema='attention-coefficient-ptx-build-v2',
            qualified=False, historical_exit_claim=False, candidate_only=True, failure=None,
            resolved_input_closure_complete=True, resolved_input_closure_sha256=e.digest(closure),
            original_exit=0, postcheck_exit=0, final_exit=0, source_archive=ref(source_archive),
            raw_ptx_sha256=e.digest(raw), expected_raw_sha256=e.digest(raw),
            transformed_ptx_sha256=e.digest(self.ptx), expected_ptx_sha256=e.digest(self.ptx)))
        sums(device / 'SHA256SUMS', sorted(p for p in device.rglob('*') if p.is_file()
            and p.relative_to(device).parts[0] not in builder['OWNED_CACHES'] | {'src'}))
        manifest = e.parse(self.manifest.read_text())
        manifest['builds']['ours'].update(source_revision='source-archive:' + e.digest(source_archive),
            source_tree_sha256=e.parse(sidecar.read_text())['source_tree_sha256'],
            executable_sha256=e.digest(self.bundle / 'xtask'), ptx_sha256=e.digest(self.ptx),
            build_receipt_sha256=e.digest(self.bundle / 'SHA256SUMS'))
        js(self.manifest, manifest)
        self.auth_value.update(manifest=ref(self.manifest), host_attestation=ref(sidecar),
            ptx_closure=ref(closure), ptx_inventory=ref(device / 'SHA256SUMS'),
            external_review=ref(put(root / 'current-review.fixture', 'synthetic CPU admission fixture, NOT authentic review\n')))
        self.auth = root / 'current-auth.json'
        policy = js(self.q / 'ordinary-verify-policy-expectation.json',
                    dict(schema='ordinary-verify-policy-expectation-v1', expectation='ordinary-exact-default-v1'))
        self.inventory_files = [p for p in self.inventory_files
            if p not in (old_bundle / 'xtask', old_bundle / 'probes.ptx', old_tree / e.COMPARATOR.relative_to(e.ROOT))]
        self.inventory_files += [self.bundle / 'xtask', self.ptx, self.comparator, policy]
        for row in self.rows:
            stem = self.q / row['id'].replace('/', '__')
            cmd = Path(str(stem) + '.command')
            text = cmd.read_text().replace(str(old_bundle / 'xtask'), str(self.bundle / 'xtask'))
            text = text.replace(str(old_bundle / 'probes.ptx'), str(self.ptx)).replace(str(old_tree), str(self.tree))
            if not row['id'].split('/')[-1].startswith('compare'):
                arm = row['id'].split('/')[-1]
                off, mode = arm == 'off', 'decode' if arm == 'off' or arm.endswith('-decode') else 'verify'
                if off:
                    text = 'env ' + ' '.join(k + '=off' for k in e.POLICY_KEYS) + ' ' + text
                report = e.parse(Path(row['report']).read_text())
                report.update(ptx_sha256=e.digest(self.ptx), model_source=dict(
                    source_sha256=e.digest(self.model), source_dirty=False))
                if off: report['environment'].update(dict.fromkeys(e.POLICY_KEYS, 'off'))
                g = report['stream_forward']['gdn_fusion_schedule']
                g['canonical_input'] = dict(ordinary_verify_policy=dict(schema='ordinary-verify-policy-v1',
                    selection='diagnostic' if off else 'ordinary-exact',
                    source='explicit-selectors' if off else 'binary-default',
                    effective=dict.fromkeys(('input', 'output', 'mlp', 'attention'), not off)))
                if not off:
                    report['stream_forward']['canonical_target'] = dict(enabled=False)
                    c = 1 if mode == 'verify' else 0
                    g['canonical_input'].update(full_canonical_precedence=False, requested=True,
                        handles_resolved=True, qkv_enqueues=c, z_enqueues=c, conv_enqueues=c,
                        recorded_conv_enqueues=0, output=dict(requested=True, handle_resolved=True, enqueues=c),
                        verify_mlp=dict(requested=True, handles_resolved=True, **dict.fromkeys((
                            'nvfp4_swiglu_enqueues', 'nvfp4_down_add_enqueues', 'fp8_gate_enqueues',
                            'fp8_up_enqueues', 'fp8_silu_enqueues', 'fp8_down_add_enqueues'), c)),
                        verify_attention=dict(requested=True, handles_resolved=True, **dict.fromkeys((
                            'q_with_gate_enqueues', 'k_enqueues', 'v_enqueues', 'output_add_enqueues', 'split_reduce_enqueues'), c)))
                js(Path(row['report']), report)
            put(cmd, text)
        self.refresh()
        self.refresh_auth()

    def refresh_auth(self):
        js(self.q / 'qualification.json', dict(schema='parity4-qualification-v1', runner_exit_code=0,
            evidence_and_inventory_valid=True, rows=self.rows))
        self.auth_value.update(quality_rows=ref(self.q / 'rows.jsonl'),
            quality_summary=ref(self.q / 'qualification.json'), quality_inputs=ref(self.q / 'inputs.sha256'))
        js(self.auth, self.auth_value)

    def run(self, out):
        e.export(self.manifest, self.q, self.bundle, self.tree, self.reference, out,
                 self.auth, e.digest(self.auth), self.ptx)

    def bind(self):
        return e.bind_current(e.Inputs(), self.auth, e.digest(self.auth), self.bundle,
            self.tree, self.ptx, self.manifest, e.parse(self.manifest.read_text())['builds']['ours'])


class CurrentExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.f = CurrentFixture(Path(cls.temp.name).resolve())

    @classmethod
    def tearDownClass(cls): cls.temp.cleanup()

    def setUp(self):
        self.previous = e.EVIDENCE
        e.EVIDENCE = self.f.contract

    def tearDown(self): e.EVIDENCE = self.previous

    def test_current_full_export_uses_real_jq_comparator_and_separate_builds(self):
        f = self.f
        self.assertFalse((f.bundle / 'SOURCE_REVISION').exists())
        self.assertFalse((f.bundle / 'probes.ptx').exists())
        self.assertFalse((f.bundle / 'compare_scores.py').exists())
        f.bind()
        out = f.root / 'current-positive'
        f.run(out)
        rows = e.parse((out / 'quality-nll.json').read_text())
        provenance = e.parse((out / 'quality-provenance.json').read_text())
        binding = e.parse((out / 'current-input-binding.json').read_text())
        self.assertEqual(len(rows), 60)
        self.assertEqual({e.key_id(k) for k in e.expected_keys()}, {e.key_id(r['key']) for r in rows})
        self.assertEqual(provenance['c2_verdict'], 'INCOMPLETE')
        self.assertFalse(provenance['c1_identity_established'] or provenance['full_qualification_established'])
        self.assertEqual(binding['host']['schema'], 'current-parity-attestation-binding-v2')
        self.assertEqual(binding['host']['ptx']['path'], str(f.ptx))
        host = e.parse(Path(f.auth_value['host_attestation']['path']).read_text())
        self.assertNotEqual(binding['host']['source_tree_sha256'], host['archive']['sha256'])

    def test_current_cli_requires_complete_explicit_paths_and_pin(self):
        import contextlib, io
        f = self.f
        base = list(map(str, (f.manifest, f.q, f.bundle, f.tree, f.reference, f.root / 'unused')))
        _, legacy = e.arguments(base)
        self.assertIsNone(legacy.current_attestation)
        for extra in (['--current-ptx', str(f.ptx)], ['--current-attestation', str(f.auth)],
                      ['--current-attestation-sha256', e.digest(f.auth)],
                      *[['--current-attestation', str(f.auth), '--current-ptx', str(f.ptx),
                         '--current-attestation-sha256', pin] for pin in ('', 'A'*64, '0'*63, '0'*65)]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                e.arguments(base + extra)
            self.assertEqual(error.exception.code, 2)
        _, args = e.arguments(base + ['--current-attestation', str(f.auth),
            '--current-attestation-sha256', e.digest(f.auth), '--current-ptx', str(f.ptx)])
        self.assertEqual(args.current_ptx, f.ptx)
        for pin in (None, '', 'A'*64, '0'*64):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                e.bind_current(e.Inputs(), f.auth, pin, f.bundle, f.tree, f.ptx,
                               f.manifest, e.parse(f.manifest.read_text())['builds']['ours'])

    def test_current_actual_build_receipt_and_input_corruption_rejects(self):
        f = self.f
        device = f.ptx.parent
        paths = [f.bundle / 'xtask', f.bundle / 'SHA256SUMS', f.tree / e.RUST_ROOTS[0] / 'fixture.rs',
                 f.bundle.parent / 'source-before.sha256', f.bundle.parent / 'tests-xtask.exit',
                 Path(f.auth_value['host_attestation']['path']), Path(f.auth_value['ptx_closure']['path']),
                 Path(f.auth_value['ptx_inventory']['path']), f.ptx,
                 device / 'source-members.after.json', device / 'external-inputs.after.json',
                 device / 'wrapper.exit', device / 'build.exit', f.root / 'external-input.fixture',
                 next((device / 'target').rglob('*.d'))]
        for path in paths:
            original = path.read_bytes()
            try:
                path.write_bytes(original + b'corrupt\n')
                with self.subTest(path=path), self.assertRaises((ValueError, KeyError, OSError)):
                    f.bind()
            finally: path.write_bytes(original)
        missing = device / 'source-members.before.json'
        original = missing.read_bytes(); missing.unlink()
        try:
            with self.assertRaises((ValueError, OSError)): f.bind()
        finally: missing.write_bytes(original)

    def test_current_pinned_but_inconsistent_closure_or_legacy_host_sidecar_rejects(self):
        f = self.f
        device = f.ptx.parent
        index = device / 'SHA256SUMS'
        closure = device / 'compiler-input-closure.json'
        host = Path(f.auth_value['host_attestation']['path'])
        paths = (f.auth, index, closure, host, device / 'manifest.json', device / 'external-inputs.after.json')
        saved = {p: p.read_bytes() for p in paths}
        for mutation in ('closed', 'before-after', 'legacy-host'):
            try:
                if mutation == 'legacy-host':
                    value = e.parse(host.read_text()); value['schema'] = 'current-policy-input-attestation-v1'
                    js(host, value)
                elif mutation == 'before-after': js(device / 'external-inputs.after.json', [])
                else:
                    value = e.parse(closure.read_text()); value['closed'] = False; js(closure, value)
                    value = e.parse((device / 'manifest.json').read_text())
                    value['resolved_input_closure_sha256'] = e.digest(closure)
                    js(device / 'manifest.json', value)
                sums(index, sorted(p for p in device.rglob('*') if p.is_file() and p != index
                    and p.relative_to(device).parts[0] not in {'src', 'target'}))
                auth = e.parse(f.auth.read_text())
                auth.update(host_attestation=ref(host), ptx_closure=ref(closure), ptx_inventory=ref(index))
                js(f.auth, auth)
                with self.subTest(mutation=mutation), self.assertRaises(ValueError): f.bind()
            finally:
                for path, data in saved.items(): put(path, data)

    def test_current_policy_selector_arithmetic_and_original_status_fail_closed(self):
        f = self.f
        candidate = f.q / 'quality__bf16__512__on/manifest.json'
        control = f.q / 'quality__bf16__512__off/manifest.json'
        command = f.q / 'quality__bf16__512__off.command'
        policy = f.q / 'ordinary-verify-policy-expectation.json'
        selectors = f.q / 'candidate-selectors.json'
        saved = {p: p.read_bytes() for p in (candidate, control, command, policy, selectors)}
        saved_rows = copy.deepcopy(f.rows)
        for mutation in ('missing-policy', 'wrong-policy', 'candidate-policy', 'selector',
                         'candidate-on', 'control-on', 'control-wrapper', 'arithmetic', 'nonzero', 'model-source', 'batch-exit'):
            try:
                if mutation == 'missing-policy': policy.unlink()
                elif mutation == 'wrong-policy':
                    js(policy, dict(schema='ordinary-verify-policy-expectation-v1', expectation='wrong'))
                elif mutation == 'selector': js(selectors, {'MESH_SPECIALIZE_GDN_VERIFY_ATTENTION': 'on'})
                elif mutation == 'control-wrapper': put(command, command.read_text().replace('=off', '=on', 1))
                elif mutation == 'nonzero': f.rows[0]['exit_code'] = 124
                elif mutation != 'batch-exit':
                    path = control if mutation == 'control-on' else candidate
                    report = e.parse(path.read_text())
                    if mutation == 'candidate-policy':
                        report['stream_forward']['gdn_fusion_schedule']['canonical_input'].pop('ordinary_verify_policy')
                    elif mutation in ('candidate-on', 'control-on'):
                        report['environment'][e.POLICY_KEYS[0]] = 'on'
                    elif mutation == 'arithmetic':
                        report['stream_forward']['gdn_fusion_schedule']['canonical_input']['qkv_enqueues'] = 0
                    else: report['model_source']['source_dirty'] = True
                    js(path, report)
                if mutation != 'missing-policy':
                    f.refresh(); f.refresh_auth()
                if mutation == 'batch-exit':
                    summary = e.parse((f.q / 'qualification.json').read_text())
                    summary['runner_exit_code'] = 7; js(f.q / 'qualification.json', summary)
                    auth = e.parse(f.auth.read_text()); auth['quality_summary'] = ref(f.q / 'qualification.json')
                    js(f.auth, auth)
                with self.subTest(mutation=mutation), self.assertRaises((ValueError, KeyError, OSError)):
                    f.run(f.root / ('current-negative-' + mutation))
            finally:
                for path, data in saved.items(): put(path, data)
                f.rows = copy.deepcopy(saved_rows); f.refresh(); f.refresh_auth()


if __name__ == '__main__':
    unittest.main()
