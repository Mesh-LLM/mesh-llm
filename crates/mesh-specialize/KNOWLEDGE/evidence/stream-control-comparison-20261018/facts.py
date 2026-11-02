# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: imported by verify.py; receipt inspection only, no original imports.
from __future__ import annotations

import ast

from archive_io import OMITTED_SHA, Archive, digest, mapping, parse, require, sequence, sha, text


def comparison(archive: Archive) -> None:
    report = archive.doc('original', 'report.json')
    require(report['kind'] == 'stream-forward-equivalence-check' and report['schema_version'] == 1,
            'comparison schema')
    require(report['prompt_token_ids'] == [1] and report['prompt_tokens'] == 1
            and report['decode_steps'] == 4 and report['configured_capacity'] == 5, 'workload/report mismatch')
    require(report['arithmetic_profile'] == 'exact-a8-v1'
            and report['attention_profile'] == 'bf16-staged-fp64-exact-order-v1'
            and report['nvfp4_profile'] == 'nvfp4-native-prefill-integer-decode-v1'
            and report['ab_schedule'] == 'baseline', 'profiles mismatch')
    steps = sequence(report['steps'])
    require(len(steps) == 5 and report['all_passed'] is True, 'five steps required')
    regions = {f'layers.{index:02}.{suffix}' for index in range(64)
               for suffix in (('attention.k', 'attention.v') if index % 4 == 3
                              else ('gdn.history', 'gdn.recurrent'))}
    for index, token in enumerate((5328, 3165, 264, 220, 16)):
        step = mapping(steps[index])
        require(step['step'] == index and step['input_tokens'] == 1, 'step/input mismatch')
        require(step['legacy_past'] == step['stream_past'] == index + 1, 'cursor mismatch')
        require(step['legacy_token'] == step['stream_token'] == step['stream_cpu_greedy_token'] == token,
                'token mismatch')
        require(sha(step['legacy_logits_sha256']) == sha(step['stream_logits_sha256']), 'logit mismatch')
        state = mapping(step['state'])
        left, right = mapping(state['legacy_sha256']), mapping(state['stream_sha256'])
        require(set(left) == set(right) == regions, '128 regions required')
        require(all(sha(left[name]) == sha(right[name]) for name in regions), 'state mismatch')
        require(state['mismatched_regions'] == [] and state['kinds_equal'] ==
                {'kv': True, 'conv': True, 'recurrent': True, 'other': True}, 'state flags')
        require(all(step[key] is True for key in ('passed', 'token_equal', 'logits_equal')), 'step flags')
    readback = [mapping(row) for row in sequence(report['weight_readback'])]
    require(len(readback) == 1589 and all(row['matches'] is True for row in readback), 'weight readback')
    require(len({text(row['name']) for row in readback}) == len(readback), 'duplicate weight')
    inspection = archive.doc('original', 'comparison-inspection.json')
    require(inspection['all_passed'] is True, 'inspection failure')
    for raw, inspected in zip(steps, sequence(inspection['steps']), strict=True):
        step, observed = mapping(raw), mapping(inspected)
        require(observed['region_count'] == 128 and observed['all_region_sha_equal'] is True,
                'inspection state coverage')
        require(all(observed[key] == step[key] for key in ('step', 'legacy_token', 'stream_token',
                    'legacy_past', 'stream_past', 'legacy_logits_sha256', 'stream_logits_sha256')),
                'inspection/report binding')
    frozen = archive.raw('original', 'frozen.py').decode()
    require("'--tokens', '1'" in frozen and "'--decode-steps', '4'" in frozen, 'argv mismatch')
    require("('EXECUTION', 'stream')" in frozen and "('FP8_PROFILE', 'exact')" in frozen
            and "('DECODE_GRAPH', 'off')" in frozen and "('KV_DTYPE', 'bf16')" in frozen,
            'environment mismatch')
    tree = ast.parse(frozen)
    argv = next(node.value for node in tree.body if isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name) and node.target.id == 'ARGV')
    require(isinstance(argv, ast.Tuple) and len(argv.elts) == 15, 'argv structure')


def lifecycle(archive: Archive) -> None:
    final = archive.doc('original', 'final.json')
    require(final['exit_code'] == 1 and final['restored'] is False and final['recovery_needed'] is True
            and final['workload_rc'] == 0 and final['supervisor_wait_reaped_workload'] is False
            and final['observer_rc'] is None and len(sequence(final['errors'])) == 2, 'original failure erased')
    require(archive.doc('original', 'external-recovery.json')['final'] == final, 'failure receipt mismatch')
    summary = archive.doc('local', 'execution-summary.json')
    require(summary['overall'] == 'BLOCKED_CLEANUP_RESTORATION' and summary['restored'] is False
            and summary['proof_exists'] is False and summary['workload_exit'] == summary['checker_exit'] == 0,
            'original lifecycle relabeled')
    require(archive.doc('original', 'checker.exit.json')['returncode'] == 0, 'checker failure')
    originals = {text(row['path']).rsplit('/', 1)[1]: row['sha256'] for row in archive.rows('original')}
    before = archive.doc('recovery', 'original-hashes-before.json')
    require(len(before) == 40 and before == originals == archive.doc('recovery', 'original-hashes-after.json'),
            'original40 binding mismatch')
    require(not any(name in originals for name in ('checked-stop.json', 'wait.json', 'absence.json', 'proof.json')),
            'invented original stop/wait/absence')
    for name, receipt in mapping(archive.doc('local', 'LOCAL-FINAL-SEAL.json')['files']).items():
        row = archive.row('local', name)
        require(row['sha256'] == mapping(receipt)['sha256'], 'historical seal metadata mismatch')
        require(row['bytes'] == mapping(receipt)['bytes'], 'historical seal metadata size')
        if row['sha256'] == OMITTED_SHA:
            continue
        data = archive.raw('local', name)
        require(digest(data) == mapping(receipt)['sha256'], 'historical seal mismatch')
        require(len(data) == mapping(receipt)['bytes'], 'historical seal size')


def recovery(archive: Archive) -> None:
    doc = lambda name: archive.doc('recovery', name + '.json')
    require(len(archive.rows('recovery')) == 20, 'all 20 recovery files required')
    ready = archive.doc('original', 'READY.json')
    pre = doc('test-pre-stop')
    require(pre['InvocationID'] == ready['invocation'] and pre['ExecMainPID'] == '3169177'
            and pre['ActiveState'] == 'active' and pre['SubState'] == 'exited', 'pre-stop binding')
    stop = doc('checked-stop')
    require(stop['argv'] == ['systemctl', '--user', 'stop', ready['unit']]
            and stop['returncode'] == 0, 'exact checked stop')
    terminal = mapping(stop['terminal'])
    require(terminal['ActiveState'] == 'inactive' and terminal['MainPID'] == '0'
            and terminal['ControlGroup'] == '' and terminal['Id'] == ready['unit'], 'terminal state')
    previous = 0.0
    for name in ('absence-1', 'absence-2', 'absence-3', 'pre-restore-absence',
                 'restored-workload-absence', 'final-owned-absence'):
        scan = doc(name)
        require(scan['complete'] is True and scan['matching_workload'] == [], 'bounded absence')
        require(all(value is None for value in mapping(scan['known_pid_resolution']).values()), 'known PID alive')
        start, end = scan['started_monotonic'], scan['ended_monotonic']
        require(isinstance(start, (float, int)) and isinstance(end, (float, int)), 'scan clock type')
        require(previous < start < end, 'recovery scan order')
        previous = end
        for field in ('cgroup_before', 'cgroup_after'):
            group = mapping(scan[field])
            require(group['recursive_members'] == [] and group['path'] ==
                    '/sys/fs/cgroup' + text(mapping(ready['main'])['cgroup']), 'cgroup binding')
        require(mapping(scan['terminal_unit']) == stop['terminal'], 'terminal binding')
    complete = doc('recovery-complete')
    require(all(complete[key] is True for key in ('recovery_success', 'supervisor_absent',
                'lock_nonblocking_acquire_release', 'old_hash_manifest_unchanged', 'original_failure_preserved'))
            and complete['original_natural_wait_claimed'] is False and complete['health'] == 200,
            'bounded recovery facts')
    cleanup = doc('cleanup-complete')
    require(cleanup['three_durable_rounds'] is True and cleanup['natural_observer_wait_claimed'] is False
            and cleanup['original_final_unrevised'] is True, 'recovery limits')
    require(doc('checked-start')['returncode'] == 0 and doc('port-before-start')['stdout'] == '', 'service start')
    health = doc('restored-health200')
    require(health['health'] == 200 and health['unit'] == complete['ninfer'], 'health binding')
    ninfer = mapping(complete['ninfer'])
    old_ninfer = mapping(mapping(doc('services-before')['units'])['ninfer-qwen38.service'])
    require(ninfer['ActiveState'] == 'active' and ninfer['MainPID'] == '3223389'
            and ninfer['Id'] == 'ninfer-qwen38.service' and ninfer['InvocationID'] != old_ninfer['InvocationID']
            and ninfer['FragmentPath'] == old_ninfer['FragmentPath'] and old_ninfer['ActiveState'] == 'inactive',
            'service identity/restoration binding')
    before = doc('supervisor-before')
    admission = doc('supervisor-signal-admission')
    require(admission['before_pidfd_open'] == admission['after_pidfd_open'] == before
            == health['supervisor_lock'] == cleanup['supervisor_lock'], 'pidfd identity/lock binding')
    require(mapping(before['identity'])['ppid'] == 1 and admission['signal'] == 'SIGTERM'
            and admission['health'] == 200, 'supervisor signal scope')
    disappearance = doc('supervisor-disappearance')
    require(disappearance['reaping'] == 'kernel-observed disappearance under PID1, no waitpid claim'
            and disappearance['original_parent_absent'] is True, 'waitpid overclaim')
    observations = [mapping(row) for row in sequence(disappearance['observations'])]
    require(observations[-1]['identity'] is None, 'supervisor disappearance')
    times = [row['monotonic'] for row in observations]
    require(all(isinstance(value, (float, int)) for value in times), 'disappearance clock')
    require(times == sorted(times) and mapping(observations[0]['identity'])['pid'] ==
            mapping(before['identity'])['pid'], 'disappearance identity/order')
    require(mapping(doc('restored-workload-absence'))['ended_monotonic'] < times[0]
            and times[-1] < mapping(doc('final-owned-absence'))['started_monotonic'], 'restoration/disappearance order')
    require(complete['comfy'] == mapping(doc('services-before')['units'])['battlecity-comfy.service'],
            'comfy restoration scope')


def source_bindings(archive: Archive) -> None:
    pins = archive.doc('local', 'maintained.before.json')
    require(pins == archive.doc('local', 'maintained-remote.after.json'), 'historical source changed')
    for row in archive.rows('source'):
        path = text(row['path']).split('/src/', 1)[1]
        require(pins[path] == row['sha256'], 'historical Rust source binding')
        preflight = mapping(parse(archive.raw('local', 'source-preflight.stdout')))
        require(mapping(preflight['hashes'])[path] == row['sha256'] and preflight['mismatches'] == [],
                'historical build-tree source binding')
