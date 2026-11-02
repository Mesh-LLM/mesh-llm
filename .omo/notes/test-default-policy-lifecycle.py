#!/usr/bin/env python3
"""CPU-only integration fixtures for the two real default-policy helper bodies."""
import os
from pathlib import Path
import select
import re
import shlex
import sys
import shutil
import signal
import subprocess
import tempfile
import unittest

NOTES = Path(__file__).resolve().parent
SCRIPTS = ('default-policy-boundary.sh', 'default-policy-identity.sh')


def extract(name):
    source = (NOTES / name).read_text()
    start = source.index('run_command() {')
    end = source.index('\nexec 9>/tmp/mesh-specialize-gpu0.lock', start)
    traps = [line for line in source.splitlines() if line.startswith("trap 'trap \"\" HUP INT TERM; stop_active")]
    if len(traps) != 3:
        raise AssertionError('launcher signal traps changed')
    return source[start:end], '\n'.join(traps)


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='default-policy-lifecycle-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Linux normally supplies sha256sum; macOS CI can use an equivalent local shim.
        if shutil.which('sha256sum') is None:
            shim = self.root / 'sha256sum'
            shim.write_text('#!/bin/sh\nexec shasum -a 256 "$@"\n')
            shim.chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ['PATH'])
        self.fake = self.root / 'child.py'
        self.fake.write_text("import os,signal,sys\nopen(sys.argv[1],'w').write(str(os.getpid()))\nif sys.argv[2] == 'exit': sys.exit(int(sys.argv[3]))\nif sys.argv[2] == 'fifo':\n with open(sys.argv[3],'wb',buffering=0) as f: f.write(b'R')\nelse: os.write(int(sys.argv[3]),b'R')\nsignal.pause()\n")

    @staticmethod
    def child_absent(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False

    def harness(self, name, out, command):
        functions, traps = extract(name)
        script = self.root / (name + '-' + out.name + '.harness')
        script.write_text(r'''#!/usr/bin/env bash
set -euo pipefail
OUT=$1; shift
SUPERVISOR=$1; shift
ACTIVE_PID=; ACTIVE_READY=0; ACTIVE_GROUP=; ACTIVE_GROUP_UNCERTAIN=0; ACTIVE_TAG=; LAST_COMMAND_RC=0
''' + functions + r'''
finish_fixture() {
    local rc=$?
    trap - EXIT HUP INT TERM
    if [[ -n $ACTIVE_PID ]]; then stop_active TERM; fi
    if [[ ! -f $OUT/interrupted.exit-code ]] && (( LAST_COMMAND_RC != 0 )); then rc=$LAST_COMMAND_RC; fi
    printf '%s\n' "$rc" > "$OUT/postcheck-entry.exit-code"
    printf '%s\n' "${ACTIVE_PID:-absent}" > "$OUT/postcheck-entry.active"
    if [[ -s $OUT/pid ]]; then
        if kill -0 "$(<"$OUT/pid")" 2>/dev/null; then printf 'alive\n'; else printf 'absent\n'; fi > "$OUT/postcheck-entry.child"
    fi
    exit "$rc"
}
trap finish_fixture EXIT
''' + traps + '\n' + command + '\n')
        return script

    def test_normal_exit_statuses(self):
        for name in SCRIPTS:
            for code in (0, 7):
                with self.subTest(launcher=name, code=code):
                    out = self.root / (name + '-normal-' + str(code)); out.mkdir()
                    script = self.harness(name, out, 'run_command fixture python3 "$1" "$OUT/pid" exit "$2"; exit "$COMMAND_RC"')
                    proc = subprocess.run(['bash', str(script), str(out), str(NOTES/'native-command-supervisor.py'), str(self.fake), str(code)], env=self.env, capture_output=True, text=True, timeout=20)
                    self.assertEqual(proc.returncode, code, proc.stderr)
                    self.assertEqual((out/'fixture.exit-code').read_text().strip(), str(code))
                    self.assertEqual((out/'postcheck-entry.exit-code').read_text().strip(), str(code))
                    self.assertEqual((out/'postcheck-entry.active').read_text().strip(), 'absent')

    def test_signals_after_child_ready(self):
        for name in SCRIPTS:
            for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                with self.subTest(launcher=name, signal=sig.name):
                    out = self.root / (name + '-' + sig.name); out.mkdir()
                    script = self.harness(name, out, 'run_command fixture python3 "$1" "$OUT/pid" hold "$2"; exit "$COMMAND_RC"')
                    read_fd, write_fd = os.pipe()
                    proc = subprocess.Popen(['bash', str(script), str(out), str(NOTES/'native-command-supervisor.py'), str(self.fake), str(write_fd)], env=self.env, pass_fds=(write_fd,), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    os.close(write_fd)
                    try:
                        ready, _, _ = select.select([read_fd], [], [], 20)
                        self.assertTrue(ready, 'child READY deadline')
                        self.assertEqual(os.read(read_fd, 1), b'R')
                        pid = int((out/'pid').read_text())
                        self.assertNotEqual(os.getpgid(pid), os.getsid(pid))
                        proc.send_signal(sig)
                        stdout, stderr = proc.communicate(timeout=20)
                        self.assertEqual(proc.returncode, 128 + sig, (stdout, stderr))
                        self.assertEqual((out/'fixture.exit-code').read_text().strip(), '137')
                        self.assertEqual((out/'postcheck-entry.active').read_text().strip(), 'absent')
                        self.assertEqual((out/'postcheck-entry.child').read_text().strip(), 'absent')
                        self.assertEqual((out/'postcheck-entry.exit-code').read_text().strip(), str(128 + sig))
                        with self.assertRaises(ProcessLookupError): os.kill(pid, 0)
                    finally:
                        os.close(read_fd)
                        if proc.poll() is None:
                            if (out/'pid').exists():
                                try: os.kill(int((out/'pid').read_text()), signal.SIGKILL)
                                except ProcessLookupError: pass
                            proc.kill(); proc.communicate(timeout=5)

    def test_inherited_ignored_sigint_is_reset_by_session_child(self):
        for name in SCRIPTS:
            with self.subTest(launcher=name):
                out = self.root / (name + '-ignored-int'); out.mkdir()
                script = self.harness(name, out, 'run_command fixture python3 "$1" "$OUT/pid" hold "$2"; exit "$COMMAND_RC"')
                read_fd, write_fd = os.pipe()
                proc = subprocess.Popen(['bash', str(script), str(out), str(NOTES/'native-command-supervisor.py'), str(self.fake), str(write_fd)], env=self.env, pass_fds=(write_fd,), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
                os.close(write_fd)
                try:
                    ready, _, _ = select.select([read_fd], [], [], 20)
                    self.assertTrue(ready, 'child READY deadline')
                    self.assertEqual(os.read(read_fd, 1), b'R')
                    pid = int((out/'pid').read_text())
                    self.assertNotEqual(os.getpgid(pid), os.getsid(pid))
                    os.kill(pid, signal.SIGINT)
                    stdout, stderr = proc.communicate(timeout=20)
                    self.assertEqual(proc.returncode, 130, (stdout, stderr))
                    self.assertEqual((out/'fixture.exit-code').read_text().strip(), '130')
                    self.assertEqual((out/'postcheck-entry.child').read_text().strip(), 'absent')
                    self.assertTrue(self.child_absent(pid))
                finally:
                    os.close(read_fd)
                    if proc.poll() is None:
                        if (out/'pid').exists():
                            try: os.kill(int((out/'pid').read_text()), signal.SIGKILL)
                            except ProcessLookupError: pass
                        proc.kill(); proc.communicate(timeout=5)

    def test_setup_requires_parent_ack_before_exec(self):
        for acknowledge in (False, True):
            with self.subTest(acknowledge=acknowledge):
                out = self.root / ('preack-' + str(acknowledge)); out.mkdir()
                marker = out / 'executed'
                ready_r, ready_w = os.pipe(); ack_r, ack_w = os.pipe()
                launch = ('exec 8>&"$1" 7<&"$2"; shift 2; '
                          'exec python3 "$1" 5 /bin/sh -c '
                          '\'printf executed > "$1"\' fixture "$2"')
                proc = subprocess.Popen(['bash','-c',launch,'fixture',str(ready_w),str(ack_r),
                    str(NOTES/'native-command-supervisor.py'),str(marker)],
                    pass_fds=(ready_w,ack_r),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=self.env)
                os.close(ready_w); os.close(ack_r)
                try:
                    ready, _, _ = select.select([ready_r], [], [], 5)
                    self.assertTrue(ready); self.assertEqual(os.read(ready_r,1),b'R')
                    self.assertFalse(marker.exists())
                    if acknowledge:
                        os.write(ack_w,b'G'); stdout,stderr=proc.communicate(timeout=5)
                        self.assertEqual(proc.returncode,0,(stdout,stderr)); self.assertEqual(marker.read_text(),'executed')
                    else:
                        proc.kill(); stdout,stderr=proc.communicate(timeout=5)
                        self.assertEqual(proc.returncode,-signal.SIGKILL,(stdout,stderr)); self.assertFalse(marker.exists())
                        self.assertTrue(self.child_absent(proc.pid))
                finally:
                    os.close(ready_r); os.close(ack_w)
                    if proc.poll() is None: proc.kill(); proc.communicate(timeout=5)

    def test_supervisor_deadline_reaps_work(self):
        ready = self.root/'deadline-ready'; ack = self.root/'deadline-ack'; work = self.root/'deadline-work'
        for path in (ready, ack, work): os.mkfifo(path)
        pidfile = self.root/'deadline.pid'
        launch = ('exec 8<>"$1" 7<>"$2"; shift 2; '
                  'exec python3 "$1" 1 python3 "$2" "$3" fifo "$4"')
        proc = subprocess.Popen(['bash','-c',launch,'fixture',str(ready),str(ack),
            str(NOTES/'native-command-supervisor.py'),str(self.fake),str(pidfile),str(work)],
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=self.env)
        ready_fd = os.open(ready, os.O_RDWR | os.O_NONBLOCK)
        ack_fd = os.open(ack, os.O_RDWR | os.O_NONBLOCK)
        work_fd = os.open(work, os.O_RDWR | os.O_NONBLOCK)
        try:
            events, _, _ = select.select([ready_fd], [], [], 5)
            self.assertTrue(events); self.assertEqual(os.read(ready_fd,1),b'R'); os.write(ack_fd,b'G')
            events, _, _ = select.select([work_fd], [], [], 5)
            self.assertTrue(events); self.assertEqual(os.read(work_fd,1),b'R')
            pid=int(pidfile.read_text()); stdout,stderr=proc.communicate(timeout=10)
            self.assertEqual(proc.returncode,124,(stdout,stderr)); self.assertTrue(self.child_absent(pid))
        finally:
            for fd in (ready_fd,ack_fd,work_fd): os.close(fd)
            if proc.poll() is None: proc.kill(); proc.communicate(timeout=5)

    def test_setsid_setup_failure_is_not_success(self):
        for name in SCRIPTS:
            with self.subTest(launcher=name):
                out = self.root / (name + '-setup-fail'); out.mkdir()
                # Override only the setup interpreter; no work command can be launched.
                shimdir = out / 'bin'; shimdir.mkdir()
                shim = shimdir / 'python3'; shim.write_text('#!/bin/sh\nexit 42\n'); shim.chmod(0o755)
                script = self.harness(name, out, 'run_command fixture /bin/true; exit "$COMMAND_RC"')
                env = dict(self.env, PATH=str(shimdir) + os.pathsep + self.env['PATH'])
                proc = subprocess.run(['bash', str(script), str(out), str(NOTES/'native-command-supervisor.py')], env=env, capture_output=True, text=True, timeout=25)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertEqual((out/'postcheck-entry.exit-code').read_text().strip(), '2')
                self.assertNotEqual((out/'fixture.exit-code').read_text().strip(), '0')
                self.assertEqual((out/'postcheck-entry.active').read_text().strip(), 'absent')


if __name__ == '__main__':
    unittest.main()
