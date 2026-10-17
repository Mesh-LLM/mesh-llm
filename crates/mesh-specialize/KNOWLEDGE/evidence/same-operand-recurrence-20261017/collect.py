# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: /opt/homebrew/bin/python3 -B collect.py
"""Collect read-only remote receipts into this new evidence directory once."""
import base64
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = r'''
import base64, gzip, hashlib, json
from pathlib import Path
base = Path('/home/ndizazzo/dev/mesh/worktrees')
roots = dict(R=base/'same-operand-observation-20261017.2blOQe',
 B=base/'same-operand-repaired-20261017.fCj7Wq',
 pre_repair=base/'same-operand-recurrence-20261017.sVj7Be',
 operands=base/'recurrence-operands-observation-20261017.j4VTIB',
 original=base/'target-recovery-eager-20261017.5WSFKJ')
entries = []
def capture(path, local):
    size = path.stat().st_size
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            hasher.update(block)
    keep = size <= 100000
    row = dict(remote=str(path), bytes=size, sha256=hasher.hexdigest(),
        local=local if keep else None,
        reason='unchanged small original' if keep else 'exceeds per-file copy bound; full original remains remote')
    if keep:
        row['base64'] = base64.b64encode(path.read_bytes()).decode()
    entries.append(row)
for label, root in roots.items():
    for path in sorted(root.iterdir()):
        if path.is_file():
            capture(path, 'originals/'+label+'/'+path.name)
bindings = json.loads((roots['R']/'source-bindings.json').read_bytes())
for name in bindings:
    capture(roots['B']/'src'/name, 'sources/'+name)
for path in sorted((roots['B']/'reference-recipe').iterdir()):
    if path.is_file(): capture(path, 'originals/B/reference-recipe/'+path.name)
for path in (roots['B']/'bundle').iterdir():
    if path.is_file(): capture(path, 'artifacts/'+path.name)
capture(Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'), 'artifacts/model.ninfer')
raw = (roots['R']/'depth1-off.json').read_bytes()
report = json.loads(raw)
observation = json.loads((roots['R']/'independent-observation.json').read_bytes())
arrays = observation['raw_array_checks']
assert len(arrays) == 26 and sum(a['bytes'] for a in arrays.values()) == 25793088
assert hashlib.sha256(raw).hexdigest() == 'fe173c56746b4246eaf3ce99638eb8a8b46ec3dece90393e99939006f507610e'
assert hashlib.sha256((roots['R']/'receipt.sha256').read_bytes()).hexdigest() == '3c519b59a6ae01d67cf70ed10b38df7328ed8668afee1d1950cd8d7a2b58dfcf'
seal_checks = {}
for label in ['R', 'operands']:
    root = roots[label]
    rows = (root/'receipt.sha256').read_text().splitlines()
    failures = []
    for line in rows:
        expected, name = line.split('  ', 1)
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
            failures.append(name)
    seal_checks[label] = dict(entries=len(rows), mismatches=failures)
assert all(not c['mismatches'] for c in seal_checks.values())
print(json.dumps(dict(roots={k:str(v) for k,v in roots.items()}, entries=entries,
 report_gzip_bytes=len(gzip.compress(raw, mtime=0)), seal_checks=seal_checks,
 scope='all top-level regular files of five roots; B reference recipes, bound diagnostic sources, bundle and model; nested generated build trees excluded as trees, source trees bound by archived snapshots and full manifests')))
'''

if __name__ == "__main__":
    result = subprocess.run(
        ["ssh", "carrack.patio51.com", "python3 -B -"], input=REMOTE,
        text=True, capture_output=True, check=True,
    )
    inventory = json.loads(result.stdout)
    for entry in inventory["entries"]:
        if entry["local"]:
            destination = ROOT / entry["local"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(base64.b64decode(entry.pop("base64")))
    with (ROOT / "inventory.json").open("x") as stream:
        stream.write(json.dumps(inventory, indent=2) + "\n")
    print(json.dumps({"entries": len(inventory["entries"]),
                      "copied_bytes": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),
                      "seal_checks": inventory["seal_checks"]}))
