#!/usr/bin/env python3
"""Offline synthetic receipts only; never authentic inference evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('generation', Path(__file__).with_name('current-generation-quality-rows.py'))
assert spec is not None and spec.loader is not None
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def js(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')
    return path


def text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value)
    return path


def ref(path):
    return dict(path=str(path), sha256=g.digest(path))


class Export(unittest.TestCase):
    temp: Any = None
    root: Any = None
    ours: Any = None
    manifest: Any = None
    jobs: Any = None
    auth: Any = None

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = r = Path(self.temp.name)
        source = text(r / 'source/file.rs', 'fn fixture() {}\n')
        listing = text(r / 'source-listing', f'{g.digest(source)}  file.rs\n')
        build, revision = text(r / 'build-receipt', 'fixture build\n'), text(r / 'revision', 'fixture\n')
        self.ours = dict(source_revision='fixture', source_tree_sha256=g.digest(listing),
            build_receipt_sha256=g.digest(build), gpu_uuid='fixture-gpu', driver='12090', tokenizer_sha256='a'*64)
        for name, field in (('xtask', 'executable_sha256'), ('probes.ptx', 'ptx_sha256'), ('model', 'model_sha256')):
            self.ours[field] = g.digest(text(r / name, name))
        self.manifest = dict(schema='ninfer-parity-v2', pairs=7, builds=dict(ours=self.ours), cells=[], required_quality=[])
        self.jobs = []
        for kv in ('bf16', 'fp8'):
            self.manifest['required_quality'].append(dict(kind='generation', stack='default', kv=kv, context=0,
                stride=0, domain='case', mode='mtp4', case='256-token-continuation'))
            for n in (106, 512):
                for suffix in ('off', 'mtp4'):
                    depth, profile = (4 if suffix == 'mtp4' else 0), kv + '-' + suffix
                    resolved = dict(kv=kv, mtp_depth=depth, capacity=40960, chunk_rows=2048, graph='auto',
                        head='optimized' if depth else 'full', head_domain_sha256='b'*64,
                        bos_policy='raw-ids-no-transform', allocation_reuse=True,
                        sampling='greedy-temperature0-penalties0-seed0', stop_policy='fixed-output-ignore-eos')
                    cell = dict(key=dict(profile=profile, input_tokens=n), prompt_token_ids=list(range(n)),
                        prompt_sha256=g.token_hash(list(range(n))), output_tokens=256, resolved=resolved)
                    self.manifest['cells'].append(cell)
                    selectors = dict(MESH_SPECIALIZE_BENCH_TIMING='raw-ids-v2', MESH_SPECIALIZE_SAMPLING=None,
                        MESH_SPECIALIZE_PREFIX_CACHE=None, MESH_SPECIALIZE_DECODE_GRAPH=None,
                        MESH_SPECIALIZE_VERIFY_GRAPH=None, MESH_SPECIALIZE_DEVICE_POOL=None, MESH_SPECIALIZE_SPECULATION_STOP=None)
                    for pair in range(7):
                        i, position = len(self.jobs), pair % 2
                        if i % 2 != position:
                            self.jobs.append(dict(side='ninfer', cell=cell['key'], pair=pair)); i += 1
                        directory, attempt = r / f'parity-run/receipts/{i}', r / f'parity-run/attempts/{i:04}'
                        args = ['specialize', 'parity-bench-ours', '--manifest', str(r / 'parity-run/manifest.json'),
                            '--profile', profile, '--input-tokens', str(n), '--pair', str(pair), '--pair-position', str(position),
                            '--artifact', str(r / 'model'), '--ptx', str(r / 'probes.ptx'), '--output', str(directory)]
                        job = dict(executable=str(r / 'xtask'), args=args, env=[[k,v] for k,v in selectors.items() if v is not None],
                            side='ours', cell=cell['key'], pair=pair, pair_position=position, receipt_directory=str(directory))
                        self.jobs.append(job)
                        status = dict(job_index=i, observed_pair_position=position, success=True, exit_code=0, error=None, process_id=i+100)
                        js(attempt / 'command.json', job); js(attempt / 'status.json', status)
                        text(attempt / 'stdout', 'fixture stdout\n'); text(attempt / 'stderr', '')
                        native = dict(input_token_ids=cell['prompt_token_ids'], generated_token_ids=list(range(256)),
                            final_cursor_past=n+255, speculation=dict(depth=depth, stopped=False, discarded_after_stop=0, rounds=65) if depth else None,
                            request_timing=dict(contract='raw-ids-call-return-v2', retained_outputs=256, request_enter_ns=1,
                                first_accepted_output_ns=2, last_accepted_output_ns=257, result_return_ns=258,
                                request_wall_ns=257, accepted_output_wall_ns=255))
                        raw = dict(completed=True, process_id=i+100, executable_sha256=self.ours['executable_sha256'],
                            ptx_sha256=self.ours['ptx_sha256'], model_source=dict(source_dirty=False, source_sha256=self.ours['model_sha256']),
                            raw_token_identity=dict(tokenizer_sha256='a'*64, head=resolved['head'],
                                head_domain_sha256='b'*64, prompt_transform='raw-ids-no-transform'),
                            device=dict(uuid='fixture-gpu', driver_version=12090), prompt_token_ids=cell['prompt_token_ids'], fixed_output_tokens=256,
                            configured_capacity=40960, repetition_count=1, repetitions=[native], warmup=copy.deepcopy(native), speculation_mode=suffix,
                            gpu_greedy=True, benchmark_selectors=selectors, execution=dict(execution='stream',
                                stream_forward=dict(kv_dtype=kv, stream_max_rows=2048, max_rows=n)))
                        warm_count = depth + 2
                        raw['warmup']['generated_token_ids'] = list(range(warm_count))
                        raw['warmup']['final_cursor_past'] = n + warm_count - 1
                        raw['warmup']['request_timing']['retained_outputs'] = warm_count
                        js(directory / 'raw.json', raw)
                        js(directory / 'launch.json', dict(cell=cell['key'], pair=pair, pair_position=position, exit_code=0, raw_sha256=g.digest(directory / 'raw.json')))
                        for role in ('warmup', 'measured'):
                            rid = f'{i}-{role}'
                            receipt = dict(schema='ninfer-parity-v2', receipt_id=rid, request_id=rid, result_request_id=rid,
                                warmup_request_id=f'{i}-warmup' if role == 'measured' else None, side='ours', role=role, completed=True,
                                exit_code=0, build=self.ours, cell=cell['key'], resolved=resolved, pair=pair, pair_position=position,
                                process_id=f'ours-{i+100}', prompt_token_ids=cell['prompt_token_ids'], prompt_sha256=cell['prompt_sha256'],
                                prepared_prompt_count=n, generated_token_ids=list(range(256)), actual_output_count=256,
                                finish_reason='length', reused_prompt_tokens=0, request_enter_ns=1, result_return_ns=258, request_wall_ns=257)
                            if role == 'warmup':
                                receipt.update(generated_token_ids=list(range(warm_count)), actual_output_count=warm_count)
                            js(directory / (role + '.json'), receipt)
        js(r / 'parity-run/manifest.json', self.manifest)
        self.plan()
        self.auth = dict(manifest=ref(r / 'parity-run/manifest.json'), source_root=str(r / 'source'), source_listing=ref(listing),
            build_receipt=ref(build), source_revision=ref(revision), external_review=ref(text(r / 'review', 'synthetic fixture only')))

    def plan(self):
        for path in ('commands.json', 'parity-run/commands.json'):
            js(self.root / path, dict(schema='ninfer-parity-commands-v1', jobs=self.jobs))

    def run_export(self):
        files = [p for p in self.root.rglob('*') if p.is_file() and p.name not in ('inventory', 'auth.json')]
        self.auth['inventory'] = ref(text(self.root / 'inventory', ''.join(f'{g.digest(p)}  {p}\n' for p in files)))
        return g.export(self.root, js(self.root / 'auth.json', self.auth), self.root / 'out')

    def test_success(self):
        rows = self.run_export()
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(len(row['evidence']['token_ids']), 256)
            self.assertEqual(row['dispatch_count'], 65)
        self.assertFalse(json.loads((self.root / 'out/quality-provenance.json').read_text())['c1_identity_established'])

    def test_rejections(self):
        for kind in ('wrong-build', 'missing', 'nonzero', 'length', 'repeat', 'divergence', 'runaway', 'loop'):
            with self.subTest(kind=kind):
                if kind != 'wrong-build': self.doCleanups(); self.setUp()
                job = next(j for j in self.jobs if j['side']=='ours' and j['cell']==dict(profile='bf16-mtp4', input_tokens=106))
                directory = Path(job['receipt_directory'])
                path = directory / 'measured.json'
                value = json.loads(path.read_text())
                if kind == 'wrong-build': value['build']['source_revision'] = 'wrong'; js(path, value)
                elif kind == 'missing': path.unlink()
                elif kind == 'nonzero': value['exit_code'] = 1; js(path, value)
                elif kind == 'repeat': self.jobs.pop(next(i for i,j in enumerate(self.jobs) if j['side']=='ours' and j['pair']==6)); self.plan()
                else:
                    tokens = list(range(255)) if kind == 'length' else ([248044]*256 if kind == 'runaway' else (list(range(8))*32 if kind == 'loop' else [999]+list(range(1,256))))
                    value.update(generated_token_ids=tokens, actual_output_count=len(tokens)); js(path, value)
                    raw = json.loads((directory / 'raw.json').read_text())
                    raw['repetitions'][0]['generated_token_ids'] = tokens
                    raw['repetitions'][0]['request_timing']['retained_outputs'] = len(tokens)
                    raw['repetitions'][0]['final_cursor_past'] = 106+len(tokens)-1
                    js(directory / 'raw.json', raw)
                    launch = json.loads((directory / 'launch.json').read_text()); launch['raw_sha256'] = g.digest(directory / 'raw.json'); js(directory / 'launch.json', launch)
                with self.assertRaises(ValueError): self.run_export()
                self.assertEqual(json.loads((self.root / 'out/quality-generation.json').read_text()), [])
                diagnostic = json.loads((self.root / 'out/diagnostics.json').read_text())
                if kind in ('runaway', 'loop'):
                    self.assertIn('generation degeneration', diagnostic['records']['bf16']['failures'])
                if kind == 'divergence':
                    self.assertEqual(diagnostic['records']['bf16']['per_prompt']['106']['first_divergence_index'], 0)

    def raw_input(self, section, value=None, drop=False):
        directory = Path(next(j for j in self.jobs if j['side']=='ours' and j['cell']==dict(profile='bf16-mtp4', input_tokens=106))['receipt_directory'])
        raw = json.loads((directory / 'raw.json').read_text())
        native = raw['warmup'] if section == 'warmup' else raw['repetitions'][0]
        if drop: native.pop('input_token_ids')
        else: native['input_token_ids'] = value
        js(directory / 'raw.json', raw)
        launch = json.loads((directory / 'launch.json').read_text()); launch['raw_sha256'] = g.digest(directory / 'raw.json'); js(directory / 'launch.json', launch)

    def test_raw_input_token_ids_contract(self):
        self.raw_input('measured', drop=True)
        self.assertEqual(len(self.run_export()), 2)
        for section, drop, value in (('measured', False, [1, 2, 3]), ('warmup', True, None), ('warmup', False, [1, 2, 3])):
            with self.subTest(section=section, drop=drop):
                self.doCleanups(); self.setUp()
                self.raw_input(section, value, drop)
                with self.assertRaises(ValueError): self.run_export()

    def test_boundaries_and_predicates(self):
        self.assertEqual(g.first_difference(list(range(256)), list(range(255))), 255)
        self.assertEqual(g.first_difference([1,2], [1,3]), 1)
        self.assertTrue(g.runaway([248044]*8)); self.assertFalse(g.runaway([248044]*7))
        self.assertTrue(g.loop8(list(range(8))*3)); self.assertFalse(g.loop8(list(range(8))*2))


if __name__ == '__main__':
    unittest.main()
