# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3.12 -B finalize.py; owned archive only, inputs read-only.
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from archive_io import digest, require, text
from collect import BUILD, O, R, SOURCES, local, remote
from test_tamper import reseal
from verify import load, verify

ROOT = Path(__file__).resolve().parent


def main() -> None:
    archive = load(ROOT)
    current = {'local': local('hash'), 'original': remote(O, 'hash'),
               'recovery': remote(R, 'hash'), 'source': remote(BUILD, 'hash', SOURCES)}
    counts = {}
    for namespace, rows in current.items():
        expected = [{key: row[key] for key in ('path', 'sha256', 'bytes')}
                    for row in archive.rows(namespace)]
        require(rows == expected, 'post-validation originals changed: ' + namespace)
        counts[namespace] = len(rows)
    reseal(ROOT)
    verify(ROOT)
    result = subprocess.run([sys.executable, '-B', '-m', 'unittest', '-v', 'test_tamper'],
                            cwd=ROOT, capture_output=True, text=True, check=True)
    receipt = {'python': sys.version, 'tamper_tests_exit': result.returncode,
               'tamper_tests_stderr': result.stderr, 'tamper_tests_stdout': result.stdout,
               'original_inputs_unchanged_after_validation': counts,
               'inventory_sha256': digest((ROOT / 'inventory.json').read_bytes()),
               'authored_syntax': 'compile() all authored modules and embedded REMOTE snippet; no original execution',
               'archived_syntax': 'compile() every archived Python source; no original imports or execution',
               'lsp': 'unavailable: basedpyright not installed; prior installation declined',
               'review': 'PENDING', 'gpu_cargo_service_process_actions': False}
    (ROOT / 'validation.json').write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    reseal(ROOT)
    verify(ROOT)
    for path in ROOT.rglob('*'):
        path.chmod(0o555 if path.is_dir() else 0o444)
    ROOT.chmod(0o555)
    print(json.dumps({'files': len([path for path in ROOT.rglob('*') if path.is_file()]),
                      'total_bytes': sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file()),
                      'seal_sha256': digest((ROOT / 'seal.json').read_bytes()),
                      'inventory_sha256': digest((ROOT / 'inventory.json').read_bytes()),
                      'unchanged_inputs': counts}, indent=2))


if __name__ == '__main__':
    main()
