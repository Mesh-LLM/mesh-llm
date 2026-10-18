# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3.13 -B test_verify.py
"""Exercise verifier rejection using isolated, resealed tamper copies."""
import hashlib
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def seal(root: Path) -> None:
    inventory = json.loads((root/'inventory.json').read_text())
    for row in inventory:
        if row['retained'] is not None:
            path = root/row['retained']
            data = path.read_bytes()
            if path.suffix == '.gz':
                data = gzip.decompress(data)
            row['sha256'] = hashlib.sha256(data).hexdigest()
            row['bytes'] = len(data)
    (root/'inventory.json').write_text(json.dumps(inventory))
    for name in ('collection-before.json.gz','collection-after.json.gz'):
        (root/name).write_bytes(gzip.compress(json.dumps(inventory).encode(),mtime=0))
    records = {}
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.name != 'seal.json':
            data = path.read_bytes()
            records[str(path.relative_to(root))] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    (root/'seal.json').write_text(json.dumps(records, indent=2)+'\n')


def run_tests() -> None:
    source = Path(__file__).resolve().parent
    cases = ('valid','missing','extra','corrupt','result','failed-exit','sandbox','lock','source','symlink')
    for case in cases:
        with tempfile.TemporaryDirectory(prefix='selected-linux-tamper-') as temporary:
            root = Path(temporary)/'package'
            shutil.copytree(source,root)
            for path in root.rglob('*'):
                path.chmod(0o755 if path.is_dir() else 0o644)
            root.chmod(0o755)
            match case:
                case 'missing':
                    (root/'success/reference-tests.log').unlink()
                case 'extra':
                    (root/'extra').write_bytes(b'extra')
                case 'corrupt':
                    (root/'success/reference-tests.log').write_bytes(b'corrupt')
                case 'result':
                    path = root/'success/runner/result.json'
                    data = json.loads(path.read_text())
                    data['comparisons'][0]['status'] = 'FAIL'
                    path.write_text(json.dumps(data))
                    seal(root)
                case 'failed-exit':
                    (root/'failed/exit-codes.txt').write_text('process_exit=0\n')
                    seal(root)
                case 'sandbox':
                    (root/'success/sandbox.txt').write_text('MemoryMax=infinity\nPrivateDevices=no\nDevicePolicy=auto\n')
                    seal(root)
                case 'lock':
                    path = root/'success/runner/Cargo.lock'
                    path.write_text(path.read_text().replace('1.0.154','1.0.151'))
                    seal(root)
                case 'source':
                    path = root/'success/src/crates/mesh-specialize/reference/gdn_selected_recurrent.rs'
                    path.write_bytes(path.read_bytes()+b'\n')
                    seal(root)
                case 'symlink':
                    path = root/'success/negative.log'
                    path.unlink()
                    path.symlink_to(source/'success/negative.log')
                case 'valid':
                    pass
                case _:
                    raise AssertionError(case)
            result = subprocess.run([sys.executable,'-B',str(source/'verify.py'),str(root)],capture_output=True,text=True)
            assert (result.returncode == 0) == (case == 'valid'), (case,result.stdout,result.stderr)
            print(case, 'exit='+str(result.returncode), 'PASS')


if __name__ == '__main__':
    run_tests()
