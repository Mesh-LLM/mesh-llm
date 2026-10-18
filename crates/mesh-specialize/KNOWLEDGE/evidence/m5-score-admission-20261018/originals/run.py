# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 m5-admission-run.py ROOT [cleanup]
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(sys.argv[1])
ORIGINAL = Path('/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk')
BINARY = ORIGINAL / 'bundle/xtask'
PTX = ORIGINAL / 'bundle/probes.ptx'
MODEL = Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
CORPUS = Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json')
PINS = {str(BINARY): '7ca3910c4c8c728d8231043d2ff57dcd200143a5cd227f153e4d796f3a581191', str(PTX): '0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e', str(MODEL): '74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82', str(CORPUS): 'c5dafca42f0456fd913516c38f34cdbb6638bac9764b5ec9b12f54dc44b43f70'}
UNITS = ('ninfer-qwen38.service', 'battlecity-comfy.service')
COMMON = dict(EXECUTION='stream', KV_DTYPE='bf16', SCORE_LOGITS_HASH='on', SCORE_FORWARD_ROWS='1', DECODE_GRAPH='off', VERIFY_GRAPH='off')
BASELINE = dict(SCORE_MODE='decode', FP8_PROFILE='exact', FP8_DECODE_SCHEDULE='vector16', FP8_QUANTIZE_SCHEDULE='baseline', FP8_RESIDUAL_SCHEDULE='separate', FP8_SWIGLU_PREFILL_SCHEDULE='split', NVFP4_PROFILE='baseline', NVFP4_DECODE_SCHEDULE='prmt', NVFP4_PREFILL_SCHEDULE='wide', NVFP4_SWIGLU_SCHEDULE='separate', NVFP4_SWIGLU_PREFILL_SCHEDULE='split', NVFP4_LINEAR_ADD_PREFILL_SCHEDULE='split', NVFP4_DOWN_DECODE='off', ATTENTION_PROFILE='staged-fp64', STAGED_FP64_SCHEDULE='serial-v1', PROMPT_ATTENTION='baseline', GDN_DECODE_SCHEDULE='baseline', GDN_PREFILL_SCHEDULE='recurrent', GDN_FUSION_SCHEDULE='separate', GDN_GATING_SCHEDULE='split', GDN_CONV_PREFILL_SCHEDULE='split', GDN_NORM_PREFILL_SCHEDULE='split', GATED_RMSNORM='off', AB_SCHEDULE='baseline', DECODE_SILU='repo', NORM_KERNEL='legacy', HEAD_SCHEDULE='gemv', VERIFY_SCHEDULE='baseline')


def save(name: str, value) -> None:
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def capture(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, text=True, capture_output=True, check=False)


def states() -> dict:
    result = {}
    for unit in UNITS:
        command = capture(['systemctl', '--user', 'show', unit, '-p', 'Id', '-p', 'ActiveState', '-p', 'SubState', '-p', 'FragmentPath', '-p', 'ControlGroup', '-p', 'MainPID'])
        assert command.returncode == 0, command.stderr
        result[unit] = dict(line.split('=', 1) for line in command.stdout.splitlines())
    return result


def snapshot_sources() -> dict:
    expected = json.loads((ROOT / 'source.expected.json').read_text())
    return {name: sha(ORIGINAL / 'src' / name) for name in expected}


def health(name: str) -> bool:
    result = capture(['curl', '--max-time', '5', '-sS', '-o', str(ROOT / f'{name}.body'), '-w', '%{http_code}', 'http://127.0.0.1:1235/health'])
    save(f'{name}.json', dict(exit=result.returncode, http_code=result.stdout, stderr=result.stderr))
    return result.returncode == 0 and result.stdout == '200'


def gpu_processes(name: str) -> list[int]:
    result = capture(['nvidia-smi', '-i', '0', '--query-compute-apps=pid,process_name,gpu_uuid', '--format=csv,noheader'])
    save(name, dict(exit=result.returncode, stdout=result.stdout, stderr=result.stderr))
    assert result.returncode == 0, result.stderr
    return [int(line.split(',')[0]) for line in result.stdout.splitlines() if line.strip()]


def cleanup() -> int:
    initial = json.loads((ROOT / 'services.before.json').read_text())
    for owned in json.loads((ROOT / 'owned-groups.json').read_text()):
        try:
            os.killpg(owned, signal.SIGKILL)
        except ProcessLookupError:
            continue
    save('owned-groups.reaped.json', dict(groups=json.loads((ROOT / 'owned-groups.json').read_text()), action='SIGKILL owned groups only; absent groups already reaped'))
    restore = {}
    for unit, state in initial.items():
        if state['ActiveState'] == 'active':
            result = capture(['systemctl', '--user', 'start', unit])
            restore[unit] = dict(exit=result.returncode, stdout=result.stdout, stderr=result.stderr)
    save('services.restore.json', restore)
    healthy = False
    for attempt in range(90):
        if health(f'health.after.{attempt:02}'):
            healthy = True
            break
        time.sleep(2)
    final = states()
    save('services.after.json', final)
    for unit in UNITS:
        for key in ('Id', 'ActiveState', 'SubState', 'FragmentPath'):
            assert final[unit][key] == initial[unit][key], (unit, key, final[unit], initial[unit])
    assert healthy
    after = {name: sha(Path(name)) for name in PINS}
    save('inputs.after.json', after)
    assert after == json.loads((ROOT / 'inputs.before.json').read_text())
    sources = snapshot_sources()
    save('source.after.json', sources)
    assert sources == json.loads((ROOT / 'source.before.json').read_text())
    save('cleanup.exit.json', dict(exit=0, services_exact=True, health_http=200, originals_unchanged=True))
    return 0


def run() -> int:
    result = dict(admission_status='NOTRUN', baseline='NOTRUN', candidate='NOTRUN', model_quality_status='NOTRUN', control_quality_qualified=False, recorded_qualification=False, graph_qualification=False, native_qualification=False, safety_qualification=False, performance_qualification=False)
    save('result.json', result)
    save('owned-groups.json', [])
    initial = states()
    save('services.before.json', initial)
    try:
        expected = json.loads((ROOT / 'source.expected.json').read_text())
        sources = snapshot_sources()
        save('source.before.json', sources)
        assert sources == expected, 'SOURCE CORRESPONDENCE MISMATCH'
        inputs = {name: sha(Path(name)) for name in PINS}
        save('inputs.before.json', inputs)
        assert inputs == PINS, 'PINNED INPUT MISMATCH'
        for unit, state in initial.items():
            assert state['Id'] == unit
            assert state['FragmentPath'] == f'/home/ndizazzo/.config/systemd/user/{unit}'
            assert (state['ActiveState'], state['SubState']) in (('active', 'running'), ('inactive', 'dead'))
        assert health('health.before')
        allowed = []
        for unit, state in initial.items():
            if state['ActiveState'] == 'active':
                pid = int(state['MainPID'])
                cgroup = Path(f'/proc/{pid}/cgroup').read_text()
                save(f'{unit}.ownership.json', dict(pid=pid, cgroup=cgroup, exe=os.readlink(f'/proc/{pid}/exe')))
                assert state['ControlGroup'] and state['ControlGroup'] in cgroup
                allowed.append(pid)
        assert set(gpu_processes('gpu.before.json')).issubset(allowed), 'UNEXPECTED GPU OWNER'
        original = json.loads(CORPUS.read_text())
        entries = [entry for entry in original['streams'] if entry['id'] == 'wikitext-00']
        assert len(entries) == 1 and len(entries[0]['tokens']) >= 512
        sliced = dict(entries[0], tokens=entries[0]['tokens'][:512])
        save('slice.json', dict(corpus_id='m5-admission-20261018-' + ROOT.name + '-wikitext-00-first512', streams=[sliced]))
        import struct
        save('slice.binding.json', dict(original_corpus_id=original['corpus_id'], original_sha256=inputs[str(CORPUS)], slice_le_u32_sha256=hashlib.sha256(struct.pack('<512I', *sliced['tokens'])).hexdigest(), id=sliced['id'], domain=sliced['domain'], input_tokens=512))
        for unit, state in initial.items():
            if state['ActiveState'] == 'active':
                stopped = capture(['systemctl', '--user', 'stop', unit])
                save(f'{unit}.stop.json', dict(exit=stopped.returncode, stderr=stopped.stderr))
                assert stopped.returncode == 0
        assert not gpu_processes('gpu.exclusive.json'), 'GPU STILL OCCUPIED'
        inherited = [key for key in os.environ if key.startswith('MESH_SPECIALIZE_')]
        save('cleared-inherited-selectors.json', inherited)
        for side, selectors in [('baseline', BASELINE), ('candidate', dict(SCORE_MODE='verify'))]:
            environment = {key: value for key, value in os.environ.items() if not key.startswith('MESH_SPECIALIZE_')}
            effective = {'MESH_SPECIALIZE_' + key: value for key, value in (COMMON | selectors).items()}
            environment.update(effective)
            environment['CUDA_VISIBLE_DEVICES'] = '0'
            argv = [str(BINARY), 'specialize', 'qwen-model-score', '--artifact', str(MODEL), '--streams', str(ROOT / 'slice.json'), '--context', '512', '--stride', '256', '--ptx', str(PTX), '--device', '0', '--output', str(ROOT / side)]
            save(f'{side}.invocation.json', dict(argv=argv, selectors=effective, CUDA_VISIBLE_DEVICES='0', timeout_seconds=900, control_quality_qualified=False))
            assert not (ROOT / side).exists()
            assert not gpu_processes(f'gpu.{side}.precommand.json')
            with (ROOT / f'{side}.stdout').open('w') as stdout, (ROOT / f'{side}.stderr').open('w') as stderr:
                process = subprocess.Popen(argv, env=environment, stdout=stdout, stderr=stderr, start_new_session=True)
                save('owned-groups.json', [process.pid])
                save(f'{side}.process.json', dict(pid=process.pid, pgid=process.pid))
                try:
                    command_exit = process.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    command_exit = 124
            save(f'{side}.command.exit.json', dict(exit=command_exit))
            if command_exit != 0:
                result.update(admission_status='COMMAND_FAILED', **{side: 'COMMAND_FAILED'})
                raise AssertionError(f'{side} command exit {command_exit}')
            with (ROOT / f'{side}.check.stdout').open('w') as stdout, (ROOT / f'{side}.check.stderr').open('w') as stderr:
                checked = subprocess.run(['python3', str(ROOT / 'check.py'), str(ROOT), side], stdout=stdout, stderr=stderr, check=False)
            save(f'{side}.check.exit.json', dict(exit=checked.returncode))
            if checked.returncode != 0:
                result.update(admission_status='NOT-EXERCISED', **{side: 'CHECK_FAILED'})
                raise AssertionError(f'{side} independent check exit {checked.returncode}')
            result[side] = 'ADMITTED'
            save('result.json', result)
        result['admission_status'] = 'ADMITTED'
        save('result.json', result)
        save('orchestration.exit.json', dict(exit=0))
        return 0
    except (AssertionError, OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        result['failure'] = str(error)
        if result['admission_status'] == 'NOTRUN':
            result['admission_status'] = 'PREFLIGHT_FAILED'
        save('result.json', result)
        (ROOT / 'orchestration.failure.txt').write_text(traceback.format_exc())
        save('orchestration.exit.json', dict(exit=1))
        return 1


if __name__ == '__main__':
    with open('/tmp/mesh-specialize-gpu0.lock', 'r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        match sys.argv[2:]:
            case []:
                sys.exit(run())
            case ['cleanup']:
                sys.exit(cleanup())
            case _:
                raise AssertionError(sys.argv)
