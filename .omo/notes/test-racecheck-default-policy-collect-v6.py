#!/usr/bin/env python3
"""CPU tests of collect-v6: MEMCHECK_ID_DRIFT_POLICY=strict|waive-ids for the memcheck globalverdict row.

bf16/off family s292 (2026-11-07) blocked C1: memcheck drift `target/layers.08.gdn.recurrent: first
mismatch byte 0: 44 != 38` changed the Skip arm's last two continuation ids. v5 waives only ID-preserving
drift. v6 keeps that under both policies and, under waive-ids only, admits ID-changing drift when every
non-ID receipt check still holds. Real collector functions are sourced; only collect_command is stubbed.
"""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V5 = HERE / 'racecheck-default-policy-collect-v5.sh'
V6 = HERE / 'racecheck-default-policy-collect-v6.sh'
V5_SHA = '00f54544589c842c41df9bc50a7e6947c158c1759fbaa942ab4f11e21f0437b3'
BASH = shutil.which('bash', path='/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin') or 'bash'
ADDED = re.compile(r'(?ms)^[ \t]*# >>> collect-v6[^\n]*\n.*?^[ \t]*# <<< collect-v6\n')

TRACE_IDS = [248046, 198, 248045, 20438, 248046, 198, 248045, 248068, 198, 760, 1156, 682, 3766, 264, 1248, 20438]
DRIFT_IDS = TRACE_IDS[:14] + [20438, 883]
ERROR = 'target/layers.08.gdn.recurrent: first mismatch byte 0: 44 != 38'
PROMPT = list(range(100, 2149))
CASE = {'prompt_tokens': 2049, 'chunk_rows': 2048, 'capacity': 40960, 'output_tokens': 16, 'path': 'fresh',
        'depth': 4, 'graph': 'off', 'kv': 'bf16', 'stop_tokens': [], 'failure': 'none'}
STAGES = ['qkv_enqueues', 'z_enqueues', 'recorded_conv_enqueues']


def arm(ids):
    return {'failure': None, 'continuation': {'verify_comparisons': [], 'ordinary_ids': list(ids),
            'speculative_ids': list(ids), 'stopped': False, 'discarded_after_stop': 0}}


def receipt(run_ids=TRACE_IDS, skip_ids=TRACE_IDS, error=None):
    g = {s: 1 for s in STAGES}
    g.update(ordinary_verify_policy={'schema': 'ordinary-verify-policy-v1', 'selection': 'ordinary-exact',
             'source': 'binary-default', 'effective': {'input': True, 'output': True, 'mlp': True, 'attention': True}},
             requested=True, handles_resolved=True, full_canonical_precedence=False,
             output={'enqueues': 1, 'requested': True, 'handle_resolved': True},
             verify_mlp=dict({k: 1 for k in ('nvfp4_swiglu_enqueues', 'nvfp4_down_add_enqueues', 'fp8_gate_enqueues',
                             'fp8_up_enqueues', 'fp8_silu_enqueues', 'fp8_down_add_enqueues')},
                             requested=True, handles_resolved=True),
             verify_attention=dict({k: 1 for k in ('q_with_gate_enqueues', 'k_enqueues', 'v_enqueues',
                                   'output_add_enqueues', 'split_reduce_enqueues')},
                                   requested=True, handles_resolved=True))
    request = dict({k: v for k, v in CASE.items() if k != 'prompt_tokens'}, tokens=PROMPT)
    return {'schema': 'prefill-boundary-v2', 'claim': 'phase-b-evidence-only', 'all_passed': error is None,
            'error': error, 'request': request, 'run': arm(run_ids), 'skip': arm(skip_ids),
            'execution': {'canonical_target': {'enabled': False}, 'gdn_fusion_schedule': {'canonical_input': g}}}


HARNESS = r'''
source "$1"
OUT=$2 PROMPT=$2/prompt.txt REPLAY=/bin/false ACTIVE_GROUP_UNCERTAIN=0
CANDIDATE_ENV=(CUDA_VISIBLE_DEVICES=0)
collect_command() { printf '{"stub":true}\n' > "$OUT/$1.json"; printf '%s\n' "$1" >> "$OUT/stub-commands.txt"; return 1; }
if memcheck_native_drift_only "$3" "$OUT/report.json"; then echo VERDICT=ACCEPT; else echo VERDICT=REJECT; fi
'''


class CollectV6(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        (self.out / 'prompt.txt').write_text(', '.join(map(str, PROMPT)))
        (self.out / 'cases.json').write_text(json.dumps([CASE]))
        (self.out / 'trace-native').mkdir()
        trace = self.out / 'trace-native' / 'case-0000.json'
        trace.write_text(json.dumps(receipt()))
        (self.out / 'trace-replay.json').write_text(json.dumps({
            'schema': 'prefill-boundary-replay-v1', 'input_report_sha256': hashlib.sha256(trace.read_bytes()).hexdigest(),
            'all_passed': True, 'error': None, 'claim': 'phase-b-evidence-only',
            'comparator': 'mesh_specialize::kernels::prefill_boundary_check::compare::trials'}))
        (self.out / 'global.verdict.log').write_text('========= COMPUTE-SANITIZER\n========= ERROR SUMMARY: 0 errors\n')
        (self.out / 'globalverdict.memcheck.json').write_text(
            json.dumps({'clean_verdict': True, 'original_exit': 0, 'reported_errors': 0}, sort_keys=True))

    def tearDown(self):
        self.tmp.cleanup()

    def run_row(self, report, policy=None, script=V6, tag='globalverdict'):
        (self.out / 'report.json').write_text(json.dumps(report))
        env = {'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/sbin'}
        if policy is not None:
            env['MEMCHECK_ID_DRIFT_POLICY'] = policy
        proc = subprocess.run([BASH, '-c', HARNESS, 'x', str(script), str(self.out), tag],
                              capture_output=True, text=True, env=env)
        verdict = re.findall(r'^VERDICT=(\w+)$', proc.stdout, re.M)
        self.assertEqual(len(verdict), 1, proc.stdout + proc.stderr)
        record = self.out / (tag + '.memcheck-drift.json')
        return verdict[0], json.loads(record.read_text()) if record.exists() else None

    def assert_rejected(self, report, policy='waive-ids'):
        verdict, record = self.run_row(report, policy)
        self.assertEqual((verdict, record), ('REJECT', None))

    def test_v6_is_v5_plus_marked_blocks_only(self):
        self.assertEqual(hashlib.sha256(V5.read_bytes()).hexdigest(), V5_SHA)
        v5, v6 = V5.read_text(), V6.read_text()
        self.assertEqual(ADDED.sub('', v6), v5)
        blocks = [m.group(0).splitlines()[0].strip() for m in ADDED.finditer(v6)]
        self.assertEqual(blocks, ['# >>> collect-v6 policy header', '# >>> collect-v6 id-drift branch',
                                  '# >>> collect-v6 id-drift waiver', '# >>> collect-v6 policy validation',
                                  '# >>> collect-v6 policy record'])
        diff = subprocess.run(['diff', str(V5), str(V6)], capture_output=True, text=True).stdout
        self.assertEqual([l for l in diff.splitlines() if l.startswith('< ')], [])
        added = [l[2:] for l in diff.splitlines() if l.startswith('> ')]
        self.assertEqual(added, ''.join(m.group(0) for m in ADDED.finditer(v6)).splitlines())

    def test_bash_syntax(self):
        self.assertEqual(subprocess.run([BASH, '-n', str(V6)]).returncode, 0)

    def test_unknown_policy_value_rejected_before_any_work(self):
        proc = subprocess.run([BASH, str(V6), 'a', 'b', 'c', 'd', 'e', 'f'], capture_output=True, text=True,
                              env={'PATH': '/usr/bin:/bin', 'MEMCHECK_ID_DRIFT_POLICY': 'waive'})
        self.assertEqual(proc.returncode, 2)
        self.assertIn('MEMCHECK_ID_DRIFT_POLICY', proc.stderr)

    def test_id_preserving_drift_accepted_under_both_policies_and_v5(self):
        for script, policy in ((V5, None), (V6, None), (V6, 'strict'), (V6, 'waive-ids')):
            with self.subTest(script=script.name, policy=policy):
                for f in self.out.glob('globalverdict.memcheck-drift*'):
                    f.unlink()
                verdict, record = self.run_row(receipt(error=ERROR), policy, script)
                self.assertEqual(verdict, 'ACCEPT')
                self.assertEqual(record['schema'], 'memcheck-drift-waiver-v1')

    def test_id_changing_drift_rejected_by_v5_and_strict(self):
        for script, policy in ((V5, None), (V6, None), (V6, 'strict'), (V6, '')):
            with self.subTest(script=script.name, policy=policy):
                verdict, record = self.run_row(receipt(skip_ids=DRIFT_IDS, error=ERROR), policy, script)
                self.assertEqual((verdict, record), ('REJECT', None))
                self.assertFalse((self.out / 'globalverdict.memcheck-id-drift-substituted.json').exists())

    def test_id_changing_drift_accepted_under_waive_ids_with_v2_record(self):
        report = receipt(skip_ids=DRIFT_IDS, error=ERROR)
        verdict, record = self.run_row(report, 'waive-ids')
        self.assertEqual(verdict, 'ACCEPT')
        trace = self.out / 'trace-native' / 'case-0000.json'
        self.assertEqual(record['schema'], 'memcheck-drift-waiver-v2')
        self.assertIs(record['accepted_with_id_drift'], True)
        self.assertEqual(record['policy'], 'waive-ids')
        self.assertEqual(record['run_ids'], TRACE_IDS)
        self.assertEqual(record['skip_ids'], DRIFT_IDS)
        self.assertEqual(record['trace_ids'], {'run': TRACE_IDS, 'skip': TRACE_IDS})
        self.assertEqual(record['first_differing_index'], {'run': None, 'skip': 14})
        self.assertEqual(record['waived_error'], ERROR)
        self.assertEqual(record['report_sha256'], hashlib.sha256((self.out / 'report.json').read_bytes()).hexdigest())
        self.assertEqual(record['trace_report_sha256'], hashlib.sha256(trace.read_bytes()).hexdigest())
        self.assertEqual(len(record['checks_held']), 5)
        self.assertEqual(record['cpu_replay'], {'attempted': True, 'exit': 1, 'exact_pass': False,
                                                'counted_as_pass': False})
        self.assertEqual((self.out / 'stub-commands.txt').read_text(), 'globalverdict-replay\n')

    def test_both_arms_changed_accepted_under_waive_ids(self):
        other = [7] * 16
        verdict, record = self.run_row(receipt(run_ids=other, skip_ids=DRIFT_IDS, error=ERROR), 'waive-ids')
        self.assertEqual(verdict, 'ACCEPT')
        self.assertEqual(record['first_differing_index'], {'run': 0, 'skip': 14})

    def test_id_changing_drift_plus_receipt_violation_rejected(self):
        base = receipt(skip_ids=DRIFT_IDS, error=ERROR)
        def changed_prompt(r): r['request']['tokens'] = PROMPT[:-1] + [5]
        def bad_case_shape(r): r['request']['depth'] = 3
        def stopped(r): r['skip']['continuation']['stopped'] = True
        def arm_failure(r): r['run']['failure'] = 'boom'
        def spec_mismatch(r): r['skip']['continuation']['speculative_ids'] = TRACE_IDS
        def canonical_target(r): r['execution']['canonical_target']['enabled'] = True
        def zero_enqueues(r): r['execution']['gdn_fusion_schedule']['canonical_input']['qkv_enqueues'] = 0
        def schema(r): r['schema'] = 'prefill-boundary-v1'
        for mutate in (changed_prompt, bad_case_shape, stopped, arm_failure, spec_mismatch,
                       canonical_target, zero_enqueues, schema):
            with self.subTest(mutate.__name__):
                r = copy.deepcopy(base); mutate(r)
                self.assert_rejected(r)

    def test_non_matching_error_rejected(self):
        for error in ('target/layers.08.gdn.recurrent: mismatch', 'state/x: first mismatch byte 0: 1 != 2',
                      ERROR + '\nextra', None):
            with self.subTest(error=error):
                r = receipt(skip_ids=DRIFT_IDS, error=error)
                if error is None:
                    r['all_passed'] = False
                self.assert_rejected(r)

    def test_malformed_ids_rejected(self):
        for ids in (DRIFT_IDS[:15], DRIFT_IDS + [1], DRIFT_IDS[:15] + ['883'], DRIFT_IDS[:15] + [883.5],
                    DRIFT_IDS[:15] + [-1], DRIFT_IDS[:15] + [248320], None):
            with self.subTest(ids=ids):
                r = receipt(skip_ids=DRIFT_IDS, error=ERROR)
                r['skip']['continuation']['ordinary_ids'] = ids
                r['skip']['continuation']['speculative_ids'] = ids
                self.assert_rejected(r)

    def test_memcheck_and_trace_preconditions_required(self):
        report = receipt(skip_ids=DRIFT_IDS, error=ERROR)
        with self.subTest('dump row is never id-waived'):
            verdict, record = self.run_row(report, 'waive-ids', tag='globaldump')
            self.assertEqual((verdict, record), ('REJECT', None))
        with self.subTest('nonzero memcheck error summary'):
            log = self.out / 'global.verdict.log'
            saved = log.read_text()
            log.write_text(saved.replace('0 errors', '1 errors'))
            self.assert_rejected(report)
            log.write_text(saved)
        with self.subTest('non-clean memcheck contract record'):
            contract = self.out / 'globalverdict.memcheck.json'
            saved = contract.read_text()
            contract.write_text(json.dumps({'clean_verdict': True, 'original_exit': 0, 'reported_errors': 2}))
            self.assert_rejected(report)
            contract.write_text(saved)
        with self.subTest('trace replay missing'):
            (self.out / 'trace-replay.json').unlink()
            self.assert_rejected(report)


if __name__ == '__main__':
    unittest.main()
