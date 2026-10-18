#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B collect.py. One-time, read-only SSH collection.
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
REMOTE: Final = r'''
import base64, datetime, gzip, hashlib, json, pathlib, re, subprocess
run = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/n5-verify-observation-20261018.BsN9Ha')
build = pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk')
entries, copies, boundary = [], {}, []
def binding(p):
    with p.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    return {'bytes':p.stat().st_size, 'sha256':digest}
def retain(p, target, reason):
    before = binding(p)
    keep = target is not None
    entry = {'original':str(p), **before, 'retained':keep, 'copy':None,
             'encoding':None, 'reason':reason, 'verification':'observed rehash'}
    if keep:
        raw = p.read_bytes()
        compressed = len(raw)>12000 or p.suffix=='.rs'
        target += '.gz' if compressed else ''
        payload = gzip.compress(raw, mtime=0) if compressed else raw
        copies[target] = base64.b64encode(payload).decode()
        entry.update(copy=target, encoding='gzip' if compressed else 'identity')
    entries.append(entry)
for label, root in [('run',run),('build',build)]:
    for p in sorted(root.iterdir()):
        boundary.append({'path':str(p),'kind':'symlink' if p.is_symlink() else 'directory' if p.is_dir() else 'regular'})
        if not p.is_file() or p.is_symlink():
            continue
        omit = p.stat().st_size>1000000 and p.name!='setup-extraction-warnings.log'
        retain(p, None if omit else label+'/'+p.name,
               'oversized raw report/archive or duplicate source/preservation inventory; hash-bound omission, no arithmetic replay' if omit else 'lossless original receipt')
text = (run/'depth4-off.json').read_text()
report = json.loads(text)
start = re.search(r'"same_verify_recovery"\s*:\s*',text).end()
gate, end = json.JSONDecoder().raw_decode(text[start:])
copies['derived/gate.json.gz'] = base64.b64encode(gzip.compress(text[start:start+end].encode(),mtime=0)).decode()
legacy = {k:v for k,v in report.items() if k not in ['same_verify_recovery','layer00_diagnostic']}
copies['derived/legacy-and-inputs.json.gz'] = base64.b64encode(gzip.compress((json.dumps(legacy,indent=2,allow_nan=False)+'\n').encode(),mtime=0)).decode()
sources = json.loads((run/'source-bindings.json').read_bytes())
for name, expected in sources.items():
    p = build/'src'/name
    assert binding(p)['sha256']==expected, name
    retain(p,'sources/'+name,'frozen build source matches run source binding')
for name in ['xtask','probes.ptx']:
    retain(build/'bundle'/name,None,'executable/PTX omitted; observed rehash checked against run artifact binding')
for p in sorted((build/'src/tools/xtask').rglob('*.rs')):
    if p.name.startswith('standalone') and str(p) not in {e['original'] for e in entries}:
        retain(p,'sources/'+str(p.relative_to(build/'src')),'standalone runner source, lossless gzip')
model = pathlib.Path(report['request']['artifact_path'])
entries.append({'original':str(model),'bytes':model.stat().st_size,'sha256':report['model_source']['source_sha256'],
                'retained':False,'copy':None,'encoding':None,'verification':'manifest/report binding only; model not rehashed',
                'reason':'large model omitted; existing artifact bindings retained, not independently rehashed during collection'})
observed = {e['original']:{'bytes':e['bytes'],'sha256':e['sha256']} for e in entries if e['verification']=='observed rehash'}
after = {name:binding(pathlib.Path(name)) for name in observed}
assert observed==after, 'originals changed'
fresh = {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'read_only':True,'services':{}}
for unit in ['ninfer-qwen38.service','battlecity-comfy.service']:
    cmd=['systemctl','--user','show',unit,'--property=Id,ActiveState,SubState,MainPID']
    result=subprocess.run(cmd,capture_output=True,text=True,check=False)
    fresh['services'][unit]={'argv':cmd,'rc':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
cmd=['curl','--max-time','10','-sS','-w','\n%{http_code}','http://127.0.0.1:1235/health']
result=subprocess.run(cmd,capture_output=True,text=True,check=False)
fresh['health']={'argv':cmd,'rc':result.returncode,'stdout':result.stdout,'stderr':result.stderr}
print(json.dumps({'entries':entries,'copies':copies,'before':observed,'after':after,'boundary':boundary,'fresh':fresh}))
'''


def main() -> None:
    """Collect originals, retaining receipt bytes without executing archived tools."""
    compile(REMOTE, '<actual-remote-collection>', 'exec')
    result = subprocess.run(['ssh', 'carrack.patio51.com', 'python3 -B -c ' + shlex.quote(REMOTE)], capture_output=True, check=True)
    bundle = json.loads(result.stdout)
    for name, encoded in bundle['copies'].items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as output:
            output.write(base64.b64decode(encoded, validate=True))
    for name, value in [('bindings-before.json', bundle['before']), ('bindings-after.json', bundle['after']), ('fresh-health-services.json', bundle['fresh'])]:
        with (ROOT / name).open('x') as output:
            json.dump(value, output, indent=2, allow_nan=False)
            output.write('\n')
    inventory = {'schema':1,'review':'PENDING','entries':bundle['entries'], 'top_level_boundary':bundle['boundary'],
                 'boundary':'Every immediate regular file of the named run/build roots; no recursive inventory of directories. Additionally 28 bound frozen sources, standalone runner if present, bundle binary/PTX. Model is manifest-bound only. Nested source trees and preservation manifests are not independently replayed.',
                 'derived':{'original':str('/home/ndizazzo/dev/mesh/worktrees/n5-verify-observation-20261018.BsN9Ha/depth4-off.json'), 'bytes':111057856,'sha256':'fb6896c55429a84c1a0dd5f23e0b789ff89ab40bc5431c54cf7ec50298f9d1ed','gate':'lossless raw JSON value /same_verify_recovery, gzip; derived, not original full-array evidence','legacy':'reserialized top level excluding same_verify_recovery and layer00_diagnostic'}}
    with (ROOT / 'inventory.json').open('x') as output:
        json.dump(inventory, output, indent=2, allow_nan=False)
        output.write('\n')
    print(json.dumps({'originals':len(bundle['entries']), 'embedded_remote_syntax':'PASS', 'original_before_after_equal':bundle['before']==bundle['after']}))


if __name__ == '__main__':
    main()
