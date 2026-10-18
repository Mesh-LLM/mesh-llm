#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B tamper_tests.py. Uses and removes only owned temp copies.
from __future__ import annotations

import hashlib
import gzip
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    """Exercise the verifier with bounded copies, including resealed semantic tampering."""
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='selected-evidence-tamper-') as temporary:
        for action in ('baseline', 'modified', 'missing', 'extra', 'symlink', 'result', 'failure', 'negative', 'source', 'original', 'review'):
            fixture = Path(temporary) / action
            shutil.copytree(root, fixture)
            for path in [fixture, *fixture.rglob('*')]:
                path.chmod(0o755 if path.is_dir() else 0o644)
            match action:
                case 'baseline':
                    pass
                case 'modified':
                    with (fixture / 'originals/main.rs').open('ab') as stream:
                        stream.write(b'\n')
                case 'missing':
                    (fixture / 'originals/main.rs').unlink()
                case 'extra':
                    (fixture / 'unexpected').write_bytes(b'x')
                case 'symlink':
                    (fixture / 'unexpected').symlink_to('README.md')
                case 'result':
                    path = fixture / 'originals/result.json'
                    value = json.loads(path.read_text())
                    value['reference_run_calls'] = 2
                    path.write_text(json.dumps(value))
                case 'failure':
                    path = fixture / 'report-metadata.json.gz'
                    value = json.loads(gzip.decompress(path.read_bytes()))
                    value['all_passed'] = True
                    path.write_bytes(gzip.compress(json.dumps(value).encode(), mtime=0))
                case 'negative':
                    path = fixture / 'originals/negative-checks.json'
                    value = json.loads(path.read_text())
                    value[1]['rejected'] = False
                    path.write_text(json.dumps(value))
                case 'source':
                    path = fixture / 'sources/crates/mesh-specialize/reference/gdn_selected_recurrent.rs'
                    path.write_bytes(b'changed')
                case 'original':
                    (fixture / 'originals/source-after.sha256').write_bytes(b'changed')
                case 'review':
                    path = fixture / 'review.json'
                    value = json.loads(path.read_text())
                    value['status'] = 'COMPLETED'
                    value.pop('completed_review', None)
                    path.write_text(json.dumps(value))
            if action in ('result', 'failure', 'negative', 'source', 'original', 'review'):
                manifest = json.loads((fixture / 'manifest.json').read_text())
                for entry in manifest:
                    data = (fixture / entry['path']).read_bytes()
                    entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                data = (json.dumps(manifest, indent=2) + '\n').encode()
                (fixture / 'manifest.json').write_bytes(data)
                (fixture / 'SEAL.sha256').write_text(hashlib.sha256(data).hexdigest() + '  manifest.json\n')
            run = subprocess.run([sys.executable, '-B', str(root / 'verify.py'), str(fixture)], capture_output=True, text=True, check=False)
            assert (run.returncode == 0) == (action == 'baseline'), (action, run.stdout, run.stderr)
            print(f'{action}: verifier_exit={run.returncode}, expected={"accept" if action == "baseline" else "reject"}')
    print('PASS: baseline and 10 bounded tamper cases; owned temporary copies removed')


if __name__ == '__main__':
    main()
