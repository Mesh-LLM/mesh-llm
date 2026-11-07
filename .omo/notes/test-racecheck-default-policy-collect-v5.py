#!/usr/bin/env python3
"""CPU tests of collect-v5: collect_finish's SHA256SUMS step must survive roots larger than ARG_MAX.

bf16/off family v1 (2026-11-07) failed with `sha256sum: Argument list too long` on 26028 files.
"""
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
V4 = HERE / 'racecheck-default-policy-collect-v4.sh'
V5 = HERE / 'racecheck-default-policy-collect-v5.sh'
V4_SHA = 'ea6c5063bea3f3aef617bf485431eaf58e082d3ae3b40c7d6a87a4ea54dc86fd'


def checksum_block(script):
    text = script.read_text()
    match = re.search(r'\n    \(\n        cd "\$OUT" \|\| exit 2\n(.*?)\n    \) \|\| \{', text, re.S)
    assert match, 'checksum subshell not found in ' + str(script)
    return match.group(1)


def run_block(script, out):
    body = 'set -uo pipefail\nOUT=$1\n(\n    cd "$OUT" || exit 2\n' + checksum_block(script) + '\n)\n'
    return subprocess.run(['bash', '-c', body, 'x', str(out)], capture_output=True, text=True)


def expected_sums(out):
    files = sorted((p for p in out.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'),
                   key=lambda p: ('./' + str(p.relative_to(out))).encode())
    return ''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ./' + str(p.relative_to(out)) + '\n'
                   for p in files)


def make_family_shaped_root(out, count):
    state = out / 'out-family' / 'state-bytes'
    state.mkdir(parents=True)
    for i in range(count):
        name = hashlib.sha256(str(i).encode()).hexdigest() + '-chunk'
        (state / name).write_bytes(str(i).encode())
    (out / 'collector-status.txt').write_text('original_exit=0\npostcheck_failed=0\nfinal_exit=0\n')


class CollectV5(unittest.TestCase):
    def test_v4_pinned_and_only_checksum_step_changed(self):
        self.assertEqual(hashlib.sha256(V4.read_bytes()).hexdigest(), V4_SHA)
        diff = subprocess.run(['diff', str(V4), str(V5)], capture_output=True, text=True).stdout
        changed = [l for l in diff.splitlines() if l[:2] in ('< ', '> ')]
        self.assertEqual(changed, [
            '<     local -a files=()',
            "<         mapfile -d '' -t files < <(find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z)",
            '<         sha256sum "${files[@]}" > SHA256SUMS',
            '>         # collect-v5: stream names through xargs; a full family root exceeds ARG_MAX (26028 files, 2026-11-07).',
            '>         set -o pipefail',
            ">         find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum > SHA256SUMS",
        ])

    def test_small_root_matches_v4_bytes(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for root in (Path(a), Path(b)):
                make_family_shaped_root(root, 50)
            self.assertEqual(run_block(V4, Path(a)).returncode, 0)
            self.assertEqual(run_block(V5, Path(b)).returncode, 0)
            self.assertEqual((Path(a) / 'SHA256SUMS').read_text(), (Path(b) / 'SHA256SUMS').read_text())
            self.assertEqual((Path(b) / 'SHA256SUMS').read_text(), expected_sums(Path(b)))

    def test_root_beyond_arg_max_v4_fails_v5_complete(self):
        arg_max = int(subprocess.run(['getconf', 'ARG_MAX'], capture_output=True, text=True).stdout)
        min_argument_bytes = 80
        count = arg_max // min_argument_bytes + 2000
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for root in (Path(a), Path(b)):
                make_family_shaped_root(root, count)
            old = run_block(V4, Path(a))
            self.assertNotEqual(old.returncode, 0)
            self.assertIn('Argument list too long', old.stderr)
            new = run_block(V5, Path(b))
            self.assertEqual(new.returncode, 0, new.stderr)
            sums = (Path(b) / 'SHA256SUMS').read_text()
            self.assertEqual(sums, expected_sums(Path(b)))
            self.assertEqual(len(sums.splitlines()), count + 1)

    def test_hash_failure_propagates(self):
        with tempfile.TemporaryDirectory() as a:
            make_family_shaped_root(Path(a), 5)
            locked = Path(a) / 'unreadable.bin'
            locked.write_bytes(b'x')
            locked.chmod(0)
            try:
                self.assertNotEqual(run_block(V5, Path(a)).returncode, 0)
            finally:
                locked.chmod(0o600)


if __name__ == '__main__':
    unittest.main()
