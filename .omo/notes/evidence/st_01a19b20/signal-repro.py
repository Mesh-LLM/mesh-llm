#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import select
import signal
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--applied', action='store_true', help='launcher already contains the signal patch')
args = parser.parse_args()
source = Path('.omo/notes/attention-qk-device-gates.sh').read_text()
old = '    [[ $post == 0 ]] || rc=2\n'
new = '    [[ $post == 0 || $rc != 0 ]] || rc=2\n'
anchor = 'trap finish_qk EXIT\n'
signal_traps = "trap 'exit 143' TERM\ntrap 'exit 130' INT\n"
assert source.count(anchor) == 1
if args.applied:
    assert source.count(new) == 1 and source.count(old) == 0
    assert source.count(anchor + signal_traps) == 1
    assert source.count("trap 'exit 143' TERM\n") == 1
    assert source.count("trap 'exit 130' INT\n") == 1
    baseline_source = source.replace(new, old, 1).replace(anchor + signal_traps, anchor, 1)
    proposed = source
else:
    assert source.count(old) == 1 and source.count(new) == 0
    assert source.count("trap 'exit 143' TERM\n") == 0
    assert source.count("trap 'exit 130' INT\n") == 0
    baseline_source = source
    proposed = source.replace(old, new, 1).replace(anchor, anchor + signal_traps, 1)
with tempfile.TemporaryDirectory(prefix='qk-signal-qa-') as temp:
    root = Path(temp)
    env = os.environ.copy()
    for name in ('TMPDIR', 'NODE_COMPILE_CACHE', 'BUN_RUNTIME_TRANSPILER_CACHE_PATH'):
        path = root / name
        path.mkdir()
        env[name] = str(path)
    candidate = root / 'attention-qk-device-gates.sh'
    candidate.write_text(proposed)
    for cmd in (['bash', '-n', str(candidate)], ['shellcheck', str(candidate)]):
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=15)
        print('COMMAND', ' '.join(cmd), 'exit', result.returncode, flush=True)
        if result.stdout or result.stderr:
            print(result.stdout + result.stderr, flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
    def run(label, script, sig, bad_post):
        out = root / label
        out.mkdir()
        input_file = out / 'input'
        input_file.write_text('original\n')
        digest = subprocess.run(['sha256sum', str(input_file)], capture_output=True, text=True, check=True, env=env).stdout
        (out / 'inputs.sha256').write_text(digest)
        if bad_post:
            input_file.write_text('changed\n')
        function = script.split('finish_qk() {\n', 1)[1].split('\nsha256sum "$SCRIPT"', 1)[0]
        traps = script.split(anchor, 1)[1].split('observed=1\n', 1)[0]
        read_ready, write_ready = os.pipe()
        read_release, write_release = os.pipe()
        shell = ('set -euo pipefail\nOUT=$1\nobserved=0\nfinish_qk() {\n' + function + '\n' + anchor + traps +
                 'python3 -c \'import os,sys; os.write(int(sys.argv[1]), b"R"); os.read(int(sys.argv[2]), 1)\' "$2" "$3"\n')
        proc = None
        try:
            proc = subprocess.Popen(['bash', '-c', shell, 'qa', str(out), str(write_ready), str(read_release)],
                                    pass_fds=(write_ready, read_release), env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            os.close(write_ready); write_ready = -1
            os.close(read_release); read_release = -1
            ready, _, _ = select.select([read_ready], [], [], 5)
            if not ready or os.read(read_ready, 1) != b'R':
                raise RuntimeError('child readiness not received')
            os.kill(proc.pid, sig)
            os.write(write_release, b'X')
            stdout, stderr = proc.communicate(timeout=10)
            code = (out / 'runner.exit-code').read_text().strip()
            post = (out / 'postcheck.exit-code').read_text().strip()
            print(f'{label}: signal={sig.name} process={proc.returncode} runner={code} postcheck={post} stdout={stdout!r} stderr={stderr!r}', flush=True)
            return proc.returncode, code, post
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.communicate(timeout=5)
            for fd in (read_ready, write_ready, read_release, write_release):
                if fd != -1:
                    os.close(fd)
    baseline = run('baseline-term', baseline_source, signal.SIGTERM, False)
    assert baseline[0] in (-signal.SIGTERM, 143) and baseline[1:] == ('0', '0'), baseline
    for sig, expected in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
        for bad in (False, True):
            result = run(f'proposed-{sig.name}-badpost-{bad}', proposed, sig, bad)
            assert result == (expected, str(expected), str(int(bad))), result
    print('ALL ASSERTIONS PASSED; temporary directory and child processes cleaned on exit', flush=True)
