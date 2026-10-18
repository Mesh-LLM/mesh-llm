# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B test_verify.py. Mutations only in unique owned tempdirs.
from __future__ import annotations

from collections.abc import Callable
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def rewrite(path: Path, change: Callable) -> None:
    raw=path.read_bytes()
    value=json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)
    change(value)
    raw=(json.dumps(value,allow_nan=False)+'\n').encode()
    path.write_bytes(gzip.compress(raw,mtime=0) if path.suffix=='.gz' else raw)


def semantic(root: Path, name: str, change: Callable) -> None:
    rewrite(root/name,change)
    raw=(root/name).read_bytes()
    rewrite(root/'manifest.json',lambda manifest:manifest['files'].__setitem__(name,{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}))


def main() -> None:
    gate='derived/gate.json.gz'
    cases=[
        ('comparison-hash',lambda root:semantic(root,gate,lambda data:data['comparisons'][0].__setitem__('actual','0'*64))),
        ('coordinated-hash-change',lambda root:semantic(root,gate,lambda data:data['comparisons'][0].update(actual='0'*64,expected='0'*64))),
        ('counter',lambda root:semantic(root,gate,lambda data:data['state_history_comparisons'].__setitem__('pass',479))),
        ('capture-map',lambda root:semantic(root,gate,lambda data:data['captured_layers'][1].__setitem__('physical_layer',0))),
        ('width2-descriptor',lambda root:semantic(root,gate,lambda data:data['captured_layers'][0]['fields'][2].__setitem__('bytes',16384))),
        ('missing-projected',lambda root:semantic(root,gate,lambda data:data['captured_layers'][0]['fields'].pop())),
        ('ordered-membership',lambda root:semantic(root,gate,lambda data:data['comparisons'].reverse())),
        ('prefix5-removal',lambda root:semantic(root,gate,lambda data:data.__setitem__('comparisons',[item for item in data['comparisons'] if not item['name'].startswith('prefix5/layer')]))),
        ('comparison-flag',lambda root:semantic(root,gate,lambda data:data['comparisons'][0].__setitem__('passed',False))),
        ('legacy-relabel',lambda root:semantic(root,'derived/legacy-and-inputs.json.gz',lambda data:data.__setitem__('all_passed',True))),
        ('arithmetic-claim',lambda root:semantic(root,'derived/legacy-and-inputs.json.gz',lambda data:data.__setitem__('source_arithmetic_qualified',True))),
        ('workload-relabel',lambda root:semantic(root,'run/workload-exit.json',lambda data:data.__setitem__('rc',0))),
        ('missing',lambda root:(root/'run/workload-exit.json').unlink()),
        ('extra',lambda root:(root/'extra').write_bytes(b'extra')),
        ('altered-receipt',lambda root:(root/'run/workload-exit.json').write_bytes(b'{}')),
        ('unsafe-path',lambda root:rewrite(root/'manifest.json',lambda data:data['files'].__setitem__('../escape',{'bytes':0,'sha256':hashlib.sha256(b'').hexdigest()}))),
        ('symlink',lambda root:(root/'link').symlink_to(root/'run/workload-exit.json')),
        ('duplicate-json',lambda root:(root/'manifest.json').write_text('{"schema":1,"schema":1,"files":{}}')),
        ('nonfinite-json',lambda root:(root/'manifest.json').write_text('{"schema":NaN,"files":{}}')),
    ]
    for flag in ['independently_replayable_all_layers','model_quality_qualified','native_mtp_admitted','passing_arrays_retained','performance_claim','safety_qualified']:
        cases.append((flag,lambda root,flag=flag:semantic(root,gate,lambda data:data.__setitem__(flag,True))))
    for name,mutate in cases:
        with tempfile.TemporaryDirectory(prefix='n5-owned-tamper-') as owned:
            copy=Path(owned)/'package'
            shutil.copytree(ROOT,copy)
            copy.chmod(0o755)
            for path in copy.rglob('*'):
                path.chmod(0o755 if path.is_dir() else 0o644)
            mutate(copy)
            result=subprocess.run([sys.executable,'-B',str(ROOT/'verify.py'),str(copy)],capture_output=True,text=True,check=False)
            print(json.dumps({'case':name,'exit':result.returncode,'stdout':result.stdout,'stderr':result.stderr}))
            if result.returncode!=1:
                raise AssertionError((name,result.returncode))
    print(json.dumps({'tamper_cases':len(cases),'rejected':len(cases),'owned_temp_only':True}))


if __name__=='__main__':
    main()
