# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B collect.py; archival collection only, never runs originals.
"""Read-only collection into this owned directory, with before/after hashes."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
E: Final = Path('/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/qwen-gpu-execution-1224198be9024f468798664e62594f99')
O: Final = '/tmp/qwen-contained-gpu-1224198be9024f468798664e62594f99'
R: Final = '/tmp/qwen-recovery-1224198be9024f468798664e62594f99.VLDqPBk1'
BUILD: Final = '/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk/src'
SOURCES: Final = ('tools/xtask/src/specialize/stream_check.rs',
                  'crates/mesh-specialize/src/kernels/cuda/stream_forward/check.rs')
REMOTE: Final = '''import base64,hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
selected=sys.argv[3:]
paths=[root/p for p in selected] if selected else sorted(root.rglob('*'))
result=[]
for p in paths:
 if p.is_symlink(): raise RuntimeError('symlink input')
 if not p.is_file(): continue
 data=p.read_bytes()
 row={'path':str(p),'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
 if sys.argv[2]=='data': row['data']=base64.b64encode(data).decode()
 result.append(row)
print(json.dumps(result,sort_keys=True))
'''


def remote(root: str, mode: str, selected: tuple[str, ...] = ()):
    import shlex
    argv = ['python3', '-c', REMOTE, root, mode, *selected]
    return json.loads(subprocess.check_output(
        ['ssh', 'carrack.patio51.com', shlex.join(argv)], timeout=60))


def local(mode: str):
    rows = []
    for path in sorted(E.rglob('*')):
        if path.is_symlink():
            raise RuntimeError('symlink input')
        if path.is_file():
            data = path.read_bytes()
            row = {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
            if mode == 'data':
                row['data'] = base64.b64encode(data).decode()
            rows.append(row)
    return rows


def main() -> None:
    before = {'local': local('hash'), 'original': remote(O, 'hash'),
              'recovery': remote(R, 'hash'), 'source': remote(BUILD, 'hash', SOURCES)}
    data = {'local': local('data'), 'original': remote(O, 'data'),
            'recovery': remote(R, 'data'), 'source': remote(BUILD, 'data', SOURCES)}
    after = {'local': local('hash'), 'original': remote(O, 'hash'),
             'recovery': remote(R, 'hash'), 'source': remote(BUILD, 'hash', SOURCES)}
    if before != after:
        raise RuntimeError('originals changed during collection')
    blobs = ROOT / 'blobs'
    blobs.mkdir(exist_ok=True)
    inventory = []
    for namespace, rows in data.items():
        stripped = [{key: value for key, value in row.items() if key != 'data'} for row in rows]
        if stripped != before[namespace]:
            raise RuntimeError('collection differs from baseline')
        for row in rows:
            payload = base64.b64decode(row.pop('data'), validate=True)
            target = 'blobs/' + row['sha256'] + '.gz'
            (ROOT / target).write_bytes(gzip.compress(payload, mtime=0))
            inventory.append({**row, 'namespace': namespace, 'retained': target,
                              'encoding': 'gzip', 'before_sha256': row['sha256'],
                              'after_sha256': row['sha256']})
    (ROOT / 'inventory.json').write_text(json.dumps(inventory, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'counts': {key: len(value) for key, value in data.items()},
                      'unchanged': before == after, 'unique_blobs': len(list(blobs.iterdir()))}))


if __name__ == '__main__':
    main()
