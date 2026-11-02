#!/usr/bin/env python3
"""One owned command; retain parent to reap descendants on interruption."""
import ctypes
import os
import select
import signal
import subprocess
import sys
import time


def kill_group(pid):
    try: os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError: pass


def main():
    if len(sys.argv) < 3:
        print('usage: supervisor TIMEOUT_SECONDS COMMAND [ARG ...]', file=sys.stderr)
        return 2
    try:
        duration = int(sys.argv[1])
        if duration <= 0: raise ValueError('invalid timeout')
        if not sys.platform.startswith('linux') and sys.platform != 'darwin':
            raise OSError('unsupported platform for process reaping')
        if sys.platform.startswith('linux'):
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(36, 1, 0, 0, 0) != 0:
                raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER failed')
        os.setsid()
        for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(sig, signal.SIG_DFL)
        watched = {signal.SIGHUP, signal.SIGINT, signal.SIGTERM}
        interrupted = False
        child = None
        def stop(signum, frame):
            nonlocal interrupted
            interrupted = True
            if child is not None: kill_group(child.pid)
        for sig in watched: signal.signal(sig, stop)
        os.write(8, b'R'); os.close(8)
        ready = select.select([7], [], [], 15)[0]
        token = os.read(7, 1) if ready else b''
        os.close(7)
        if interrupted: return 137
        if token != b'G': return 2
        # Hold launch-window signals until work PID is recorded.
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
        try:
            if interrupted: return 137
            def prepare_work():
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
                for sig in watched: signal.signal(sig, signal.SIG_DFL)
            child = subprocess.Popen(sys.argv[2:], process_group=0, close_fds=False, preexec_fn=prepare_work)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
        deadline = time.monotonic() + duration
        timed_out = False
        try:
            child.wait(timeout=max(0.0, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(child.pid)
            child.wait(timeout=15)
        # A normal leader exit may leave descendants. Do not report success in that case.
        # Freeze signal handlers only while publishing the final verdict. During
        # bounded reaping they remain live so parent interruption is honored.
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            group_remained = False
        else:
            group_remained = True
            kill_group(child.pid)
        if sys.platform.startswith('linux'):
            # Linux subreaper receives orphaned descendants of this work process only.
            def reap_timeout(signum, frame): raise TimeoutError('descendant reaping deadline')
            signal.signal(signal.SIGALRM, reap_timeout)
            signal.alarm(15)
            try:
                while True:
                    try: pid, _ = os.waitpid(-1, 0)
                    except ChildProcessError: break
                    if pid <= 0: break
            finally:
                signal.alarm(0)
        old_cleanup_mask = signal.pthread_sigmask(signal.SIG_BLOCK, watched)
        try: os.killpg(child.pid, 0)
        except ProcessLookupError: group_alive = False
        else: group_alive = True
        pending = signal.sigpending().intersection(watched)
        signal.pthread_sigmask(signal.SIG_SETMASK, old_cleanup_mask)
        if group_alive: return 2
        if interrupted or pending: return 137
        if timed_out: return 124
        if group_remained: return 2
        return child.returncode if child.returncode >= 0 else 128-child.returncode
    except (OSError, ValueError, TimeoutError, subprocess.SubprocessError) as exc:
        print('native-command-supervisor:', exc, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
