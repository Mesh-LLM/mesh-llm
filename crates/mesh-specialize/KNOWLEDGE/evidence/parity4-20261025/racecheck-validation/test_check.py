import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

CHECK = Path(__file__).with_name('check.py')
spec = importlib.util.spec_from_file_location('racecheck_checker', CHECK)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class CheckerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.count = 0
        self.case = dict(prompt_tokens=2049, chunk_rows=2048, capacity=40960, output_tokens=16,
                         path='fresh', depth=4, graph='auto', kv='bf16', stop_tokens=[], failure='none')
        binary = self.ref('binary', b'fixture binary')
        prompt = self.ref('prompt', ','.join(['1'] * 2050).encode())
        self.config = dict(schema='racecheck-config-v1', scope='boundary-2049', case=self.case,
                           kv='bf16', graph='auto', selectors={},
                           environment=dict(execution='stream', stream_max_rows=2048,
                                            canonical_target='off', decode_graph='auto', verify_graph='auto'),
                           gpu=dict(device='fixture gpu', architecture='sm_120a', driver='fixture', cuda='fixture'),
                           tools={k: dict(version='fixture', binary=binary) for k in ('sanitizer', 'profiler', 'disassembler', 'replay')},
                           inputs={k: binary for k in ('xtask', 'ptx', 'model')})
        self.config['inputs']['prompt'] = prompt
        launches = lambda ordinals, classes: [dict(ordinal=o, shape='1x1x1', classes=[c]) for o, c in zip(ordinals, classes)]
        self.symbols = [dict(name='full_kernel', shared=True, mode='full', witnesses=[],
                             launches=launches([1, 3], ['full', 'full'])),
                        dict(name='capped_kernel', shared=True, mode='capped', witnesses=[2, 4],
                             launches=launches([2, 4, 5], ['full', 'tail', 'full'])),
                        dict(name='no_shared', shared=False, mode='full', witnesses=[],
                             launches=launches([6], ['ordinary']))]
        self.manifest = dict(schema='racecheck-coverage-v1', config=copy.deepcopy(self.config),
                             trace=self.ref('trace', b'raw trace'), sass=self.ref('sass', b'raw sass'), symbols=self.symbols)
        request = {k: v for k, v in self.case.items() if k != 'prompt_tokens'}
        request['tokens'] = [1] * 2049
        rounds = []
        base, remaining, draft_end = 2049, 15, 2049
        while remaining:
            proposals = min(4, remaining - 1)
            accepted = proposals
            end = base + accepted + 1
            observed = [dict(round=len(rounds), phase='Verify', target=base + proposals + 1, draft=base)]
            if proposals:
                observed += [dict(round=len(rounds), phase='Fold', target=end, draft=base),
                             dict(round=len(rounds), phase='Teacher', target=end, draft=end)]
                draft_end = end
            rounds.append(dict(base=base, proposals=proposals, accepted=accepted, observed=observed))
            base, remaining = end, remaining - accepted - 1
        def state(past):
            return dict(capacity=40960, past=past, poisoned=False, regions=[
                dict(range=dict(name='fixture', offset=0, bytes=1),
                     data=dict(path='fixture', bytes=1, sha256='0' * 64))])
        continuation = dict(ordinary_ids=list(range(16)), speculative_ids=list(range(16)),
                            stopped=False, discarded_after_stop=0, rounds=rounds,
                            accepted=[r['accepted'] for r in rounds], target=state(base), draft=state(draft_end))
        self.report = dict(schema='prefill-boundary-v2', claim='phase-b-evidence-only', all_passed=True,
                           error=None, request=request,
                           run=dict(failure=None, continuation=copy.deepcopy(continuation)),
                           skip=dict(failure=None, continuation=copy.deepcopy(continuation)))
        self.log = self.ref('log', b'========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n')
        command = self.ref('command', b'fixture command')
        report = self.ref_json('report', self.report)
        self.families = dict(schema='racecheck-families-v1', config=copy.deepcopy(self.config), families=[
            dict(tag='full', filter='full_', skip=0, count=None, race_exit=0, coverage_exit=0,
                 race_command=command, coverage_command=command, raw_dump=command, log=self.log, receipt=report, observed={'full_kernel': [1, 3]}),
            dict(tag='capped', filter='capped_', skip=1, count=3, race_exit=0, coverage_exit=0,
                 race_command=command, coverage_command=command, raw_dump=command, log=self.log, receipt=report, observed={'capped_kernel': [2, 4]})])

    def ref(self, name, contents):
        (self.root / name).write_bytes(contents)
        return dict(path=name, sha256=hashlib.sha256(contents).hexdigest())

    def ref_json(self, name, value):
        return self.ref(name, json.dumps(value, sort_keys=True).encode())

    def inputs(self, sync=True):
        if sync:
            self.manifest['trace_inventory'] = self.ref_json('trace-inventory', {x['name']: x['launches'] for x in self.symbols})
            self.manifest['sass_inventory'] = self.ref_json('sass-inventory', {x['name']: x['shared'] for x in self.symbols})
            for index, family in enumerate(self.families['families']):
                family['dump'] = self.ref_json('dump' + str(index), {k: family[k] for k in ('filter', 'skip', 'count', 'observed')})
        for name, value in [('config', self.config), ('manifest', self.manifest), ('families', self.families)]:
            (self.root / name).write_text(json.dumps(value))
        return [self.root / x for x in ('config', 'manifest', 'families')]

    def cli(self, output=None):
        inputs = self.inputs()
        self.count += 1
        out = output or self.root / ('output-' + str(self.count))
        proc = subprocess.run([sys.executable, str(CHECK), *map(str, inputs), str(out)], capture_output=True, text=True)
        return proc, out

    def test_invalid_replay_executable_rejected(self):
        proc, out = self.cli()
        self.assertEqual(proc.returncode, 1)
        self.assertFalse(json.loads(out.read_text())['passed'])

    def test_receipt_adversaries(self):
        mutations = [
            ('report error', lambda r: r.update(error='failure')),
            ('claim', lambda r: r.update(claim='other')),
            ('arm failure', lambda r: r['run'].update(failure={'site': 'capacity'})),
            ('inconsistent arms', lambda r: (r['skip']['continuation']['ordinary_ids'].__setitem__(0, 20), r['skip']['continuation']['speculative_ids'].__setitem__(0, 20))),
            ('boolean token', lambda r: (r['run']['continuation']['ordinary_ids'].__setitem__(0, True), r['run']['continuation']['speculative_ids'].__setitem__(0, True))),
            ('overflow token', lambda r: r['request']['tokens'].__setitem__(0, 4294967296)),
            ('wrong prompt', lambda r: r['request']['tokens'].__setitem__(0, 2)),
        ]
        for name, mutate in mutations:
            with self.subTest(name=name):
                report = copy.deepcopy(self.report)
                mutate(report)
                self.ref_json('mutated-report', report)
                with self.assertRaises(checker.Invalid) as failure:
                    checker.receipt(self.root / 'mutated-report', '0' * 64, self.case, [1] * 2050, self.config['tools']['replay']['binary'], self.root)
                self.assertNotIn('native replay', str(failure.exception))

    def replay_fixture(self, verdict, exit_code=0):
        # Deliberately fake executable: tests verdict parsing, never native acceptance.
        script = ('#!' + sys.executable + '\nimport json, pathlib, sys\n'
                  'v = ' + repr(verdict) + '\n'
                  'pathlib.Path(sys.argv[-1]).write_text(json.dumps(v))\n'
                  'sys.exit(' + str(exit_code) + ')\n').encode()
        ref = self.ref('replay-fixture', script)
        (self.root / 'replay-fixture').chmod(0o700)
        return ref

    def test_replay_verdict_validation_with_fake_executable(self):
        digest = self.ref_json('mutated-report', self.report)['sha256']
        verdict = dict(schema='prefill-boundary-replay-v1', input_report_sha256=digest,
                       all_passed=True, error=None, claim='phase-b-evidence-only',
                       comparator='mesh_specialize::kernels::prefill_boundary_check::compare::trials')
        def invoke(ref):
            return checker.receipt(self.root / 'mutated-report', digest, self.case, [1] * 2050, ref, self.root)
        invoke(self.replay_fixture(verdict))
        # Batch adds producer metadata. This tests Python forwarding only, using a fake replay.
        self.report.update(identity={'fixture': True}, model_source={'fixture': True})
        digest = self.ref_json('mutated-report', self.report)['sha256']
        verdict['input_report_sha256'] = digest
        invoke(self.replay_fixture(verdict))
        for key, bad in [('schema', 'other'), ('input_report_sha256', '0' * 64), ('all_passed', False),
                         ('all_passed', 1), ('error', 'error'), ('claim', 'other'), ('comparator', 'other')]:
            with self.subTest(key=key):
                invalid = dict(verdict, **{key: bad})
                with self.assertRaises(checker.Invalid): invoke(self.replay_fixture(invalid))
        with self.assertRaises(checker.Invalid): invoke(self.replay_fixture(verdict, 2))
        ref = self.replay_fixture(verdict)
        (self.root / 'replay-fixture').write_text('tampered')
        with self.assertRaises(checker.Invalid): invoke(ref)

    def test_real_replay_rejects_incomplete_report_when_executable_supplied(self):
        executable = os.environ.get('RACECHECK_TEST_REPLAY')
        if not executable:
            self.skipTest('RACECHECK_TEST_REPLAY not supplied; native integration unverified')
        path = Path(executable).resolve()
        ref = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        mutations = [
            ('missing rounds', lambda r: r['run']['continuation'].pop('rounds')),
            ('bad cursor', lambda r: r['run']['continuation']['rounds'][0]['observed'][0].update(target=0)),
            ('missing state', lambda r: r['run']['continuation'].pop('target')),
        ]
        for name, mutate in mutations:
            with self.subTest(name=name):
                report = copy.deepcopy(self.report)
                mutate(report)
                digest = self.ref_json('mutated-report', report)['sha256']
                with self.assertRaises(checker.Invalid) as failure:
                    checker.receipt(self.root / 'mutated-report', digest, self.case, [1] * 2050, ref, self.root)
                self.assertIn('native replay failed', str(failure.exception))

    def test_real_checker_acceptance_when_evidence_supplied(self):
        names = ('RACECHECK_TEST_CONFIG', 'RACECHECK_TEST_MANIFEST', 'RACECHECK_TEST_FAMILIES')
        inputs = [os.environ.get(name) for name in names]
        if not all(inputs):
            self.skipTest('real config, manifest, and families not supplied; full integration unverified')
        result = checker.validate(*inputs)
        self.assertTrue(result['passed'])
        self.assertEqual(result['scope'], 'boundary-2049')

    def test_existing_output_and_artifact_alias_refused(self):
        for name in ('binary', 'config', 'trace', 'report'):
            with self.subTest(name=name):
                self.inputs()
                path = self.root / name
                before = path.read_bytes()
                proc, _ = self.cli(path)
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(path.read_bytes(), before)
                self.assertIn('output refused', proc.stderr)
        hard = self.root / 'artifact-hardlink'
        os.link(self.root / 'binary', hard)
        proc, _ = self.cli(hard)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual((self.root / 'binary').read_bytes(), b'fixture binary')
        link = self.root / 'artifact-symlink'
        link.symlink_to(self.root / 'binary')
        proc, _ = self.cli(link)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual((self.root / 'binary').read_bytes(), b'fixture binary')

    def test_union_fixtures_with_receipt_check_explicitly_mocked(self):
        # Tests only the union code, not receipt admission or live evidence.
        with patch.object(checker, 'receipt'):
            checker.validate(*self.inputs())
            self.families['families'][0]['observed']['full_kernel'] = [1]
            with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())
            self.families['families'][0]['observed']['full_kernel'] = [1, 3]
            self.families['families'][1]['skip'] = 2
            with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())
            self.families['families'][1]['skip'] = 1
            self.symbols[1]['witnesses'] = [2]
            with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())
            self.symbols[1]['witnesses'] = [2, 4]
            self.symbols.append(dict(name='new_kernel', shared=True, mode='full', witnesses=[],
                                     launches=[dict(ordinal=7, shape='1x1x1', classes=['new'])]))
            with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())

    def test_config_and_bad_log(self):
        self.families['config']['selectors'] = {'S': 'on'}
        with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())
        self.families['config']['selectors'] = {}
        self.families['families'][0]['log'] = self.ref('bad-log', b'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\nERROR SUMMARY: 1 errors\n')
        with patch.object(checker, 'receipt'):
            with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())
            self.families['families'][0]['log'] = self.ref('bad-log', b'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\nRACECHECK SUMMARY: 0 hazards displayed (1 errors, 0 warnings)\n')
            with self.assertRaises(checker.Invalid): checker.validate(*self.inputs())


if __name__ == '__main__':
    unittest.main()
