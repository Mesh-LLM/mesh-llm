# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B native-qa-run.py OUT
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

out = Path(sys.argv[1])
root = out.parent
units = ('ninfer-qwen38.service', 'battlecity-comfy.service')
initial: list[str] = []
owned: list[subprocess.Popen] = []
calls: list[str] = json.loads((out / 'calls.json').read_text())
environment = {key: value for key, value in os.environ.items() if not key.startswith('MESH_SPECIALIZE_')}
environment.update(CUDA_VISIBLE_DEVICES='0', PYTHONDONTWRITEBYTECODE='1',
    NINFER_TRIAL_KEY='native-request-diagnostic-20261017-trou4P')
deadline = time.monotonic() + 5250


def save(name: str, value) -> None:
    (out / name).write_text(json.dumps(value, indent=2, allow_nan=False))


def launch(tag: str, command: list[str], extra: dict[str, str] | None = None) -> subprocess.Popen:
    env = environment | (extra or {})
    save(f'raw/{tag}.invocation.json', {'argv': command, 'env': env, 'cwd': str(out)})
    with (out / 'raw' / f'{tag}.log').open('xb') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
            env=env, cwd=out, start_new_session=True)
    owned.append(process)
    with (out / 'owned-pgids.jsonl').open('a') as stream:
        stream.write(json.dumps({'tag': tag, 'pid': process.pid, 'pgid': process.pid}) + '\n')
    return process


def members(pgid: int) -> list[int]:
    result = subprocess.run(['ps', '-eo', 'pid=,pgid=,stat='], capture_output=True, text=True, check=True)
    return [int(parts[0]) for line in result.stdout.splitlines()
            if len(parts := line.split()) == 3 and int(parts[1]) == pgid and not parts[2].startswith('Z')]


def drain(process: subprocess.Popen) -> None:
    for action in (signal.SIGTERM, signal.SIGKILL):
        if members(process.pid):
            os.killpg(process.pid, action)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            continue
        if not members(process.pid):
            break
    assert not members(process.pid), f'owned PGID still alive {process.pid}'
    process.wait()
    with (out / 'drained.jsonl').open('a') as stream:
        stream.write(json.dumps({'pgid': process.pid, 'rc': process.returncode, 'live_members': []}) + '\n')


def run(tag: str, command: list[str], extra: dict[str, str] | None = None) -> None:
    process = launch(tag, command, extra)
    try:
        rc = process.wait(timeout=min(900, max(1, deadline - time.monotonic())))
        save(f'raw/{tag}.exit.json', {'rc': rc})
        assert rc == 0, (tag, rc)
    finally:
        drain(process)


def check(arguments: list[str]) -> None:
    tag = '-'.join(arguments)
    run(f'check-resumed-{tag}', [sys.executable, '-B', str(out / 'scripts/native-qa-check-v2.py'), str(out), *arguments])


def health(port: int) -> bool:
    result = subprocess.run(['curl', '-sS', '--max-time', '2', '-o', '/dev/null', '-w', '%{http_code}',
        f'http://127.0.0.1:{port}/health'], capture_output=True, text=True, check=False)
    return result.returncode == 0 and result.stdout == '200'


def wait_ready(process: subprocess.Popen | None, port: int) -> None:
    limit = min(deadline, time.monotonic() + 300)
    while time.monotonic() < limit:
        if process is not None:
            assert process.poll() is None, ('server exited', process.returncode)
        if health(port):
            return
        time.sleep(2)
    raise TimeoutError(f'health readiness {port}')


def measured(tag: str) -> None:
    assert len(calls) < 12 and time.monotonic() < deadline
    calls.append(tag)
    save('calls.json', calls)
    print(f'START {len(calls)}/12 {tag}', flush=True)


def ours(mode: str, tag: str, bundle: str) -> None:
    if tag in calls:
        return
    measured(tag)
    run(tag, [str(root / bundle / 'xtask'), 'specialize', 'qwen-model-bench',
        '--artifact', '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer',
        '--tokens', '@' + str(out / 'frozen/pg19-512.txt'), '--output-tokens', '256',
        '--repetitions', '1', '--ptx', str(root / bundle / 'probes.ptx'), '--device', '0',
        '--output', str(out / 'raw' / f'{tag}.json'), '--capacity', '40960'],
        {'MESH_SPECIALIZE_SPECULATION': mode, 'MESH_SPECIALIZE_KV_DTYPE': 'bf16',
         'MESH_SPECIALIZE_EXECUTION': 'stream', 'MESH_SPECIALIZE_DECODE_GRAPH': 'auto',
         'MESH_SPECIALIZE_VERIFY_GRAPH': 'auto'})
    check(['ours', tag, mode])


def ninfer(mode: str, rep: int) -> None:
    tag = f'ninfer-{mode}-r{rep}'
    measured(tag)
    start = time.monotonic()
    args = ['/home/ndizazzo/dev/oss/ninfer/build/apps/ninfer-serve',
        '/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer', '--host', '127.0.0.1', '--port', '18235',
        '--device', '0', '--max-context', '40960', '--kv-capacity', '40960', '--max-concurrency', '1',
        '--prefill-chunk', '2048', '--no-prefix-reuse', '--greedy', '--no-thinking',
        '--default-max-tokens', '256', '--chat-template', str(out / 'frozen/chat_template.jinja'),
        '--request-log-jsonl', str(out / 'raw' / f'{tag}.requests.jsonl'),
        '--api-key', environment['NINFER_TRIAL_KEY'], '--kv-dtype', 'bf16']
    if mode == 'mtp4':
        args.extend(('--spec', 'mtp', '--draft-tokens', '4'))
    process = launch(f'{tag}-server', args)
    try:
        wait_ready(process, 18235)
        run(tag, ['/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/bundle/xtask',
            'specialize', 'baseline', '--plan', str(out / 'frozen' / f'{tag}.plan.json'),
            '--output', str(out / 'raw' / tag)])
        assert time.monotonic() - start < 900
    finally:
        drain(process)
    check(['ninfer', tag, mode])


def interrupted(number: int, frame) -> None:
    raise InterruptedError(number)


for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
    signal.signal(signum, interrupted)
signal.alarm(5250)
rc = 1
restored = True
with open('/tmp/mesh-specialize-gpu0.lock', 'a') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(['bindings'])
        for unit in units:
            result = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True)
            state = result.stdout.strip()
            assert (state, result.returncode) in (('active', 0), ('inactive', 3), ('failed', 3))
            initial.append(state)
        save('services-resume-before.json', dict(zip(units, initial)))
        save('health-resume-before.json', {'http200': health(1235)})
        for unit, state in zip(units, initial):
            if state == 'active':
                subprocess.run(['systemctl', '--user', 'stop', unit], check=True, timeout=120)
        gpu = subprocess.run(['nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader'],
            capture_output=True, text=True, check=True)
        save('gpu-resume-exclusive.json', {'pids': gpu.stdout})
        assert not gpu.stdout.strip(), 'unrelated GPU0 processes: refuse to kill'
        for mode in ('off', 'mtp4'):
            ours(mode, f'identity-{mode}-control', 'cleanHEAD-bundle')
            ours(mode, f'identity-{mode}-candidate', 'candidate-bundle')
            if not (out / 'checks' / f'identity-{mode}.json').exists():
                check(['identity', mode])
        for mode in ('off', 'mtp4'):
            ours(mode, f'cross-{mode}-AB-candidate', 'candidate-bundle')
            ninfer(mode, 1)
            ninfer(mode, 2)
            ours(mode, f'cross-{mode}-BA-candidate', 'candidate-bundle')
        check(['bindings'])
        check(['summary'])
        rc = 0
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError):
        traceback.print_exc()
    finally:
        signal.alarm(0)
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, signal.SIG_IGN)
        try:
            for process in owned:
                drain(process)
            save('owned-cleanup-proof-final.json', {'all_reaped': True,
                'live_groups': [process.pid for process in owned if members(process.pid)]})
            for unit, state in zip(units, initial):
                if state == 'active':
                    subprocess.run(['systemctl', '--user', 'start', unit], check=True, timeout=120)
            if initial and initial[0] == 'active':
                wait_ready(None, 1235)
        except (AssertionError, OSError, subprocess.SubprocessError):
            traceback.print_exc()
            restored = False
        states = {unit: subprocess.run(['systemctl', '--user', 'is-active', unit],
            capture_output=True, text=True).stdout.strip() for unit in units}
        healthy = health(1235)
        restored = restored and all(states[unit] == state for unit, state in zip(units, initial))
        save('cleanup-final.json', {'restored': restored, 'health_http': '200' if healthy else 'failed',
            'initial': dict(zip(units, initial)), 'final': states, 'run_rc': rc})
        if not restored or not healthy:
            rc = 99
        save('task-exit-final.json', {'rc': rc, 'measured_calls': len(calls), 'completed': rc == 0})
        print(f'EXIT rc={rc} measured_calls={len(calls)} restored={restored} health200={healthy}', flush=True)
sys.exit(rc)
