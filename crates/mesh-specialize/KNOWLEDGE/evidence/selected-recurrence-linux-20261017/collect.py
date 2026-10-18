# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 collect.py, collection only; never executes archived code.
"""Collect bounded, read-only snapshots of completed runs."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
MAC: Final = Path('/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/selected-cpu-qualification-20261017.UdJqjc')
REMOTE: Final = r'''
from pathlib import Path
import base64,gzip,hashlib,json,tarfile
roots = {
 'success': Path('/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-retry-20261017.YaBdDp'),
 'failed': Path('/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-20261017.PWBYYi'),
}
rows=[]
for label,root in roots.items():
 paths=[p for p in root.iterdir() if p.is_file()]
 paths += [p for p in (root/'runner').iterdir() if p.is_file()]
 manifest=root/('source-before.sha256' if label=='success' else 'exported-source-before.sha256')
 source_names=[]
 for line in manifest.read_text().splitlines():
  name=line[66:]
  if name.startswith('crates/mesh-specialize/reference/gdn_selected_recurrent') or name in ('crates/mesh-specialize/src/reference.rs','crates/mesh-specialize/Cargo.toml'):
   source_names.append(name)
 paths += [root/'src'/name for name in source_names]
 if label=='success':
  paths.append(root/'target/debug/qualify')
  paths += list((root/'target/debug/deps').glob('mesh_specialize-*'))
  for line in (root/'locked-packages.tsv').read_text().splitlines():
   fields=line.split('\t')
   if len(fields)>3 and fields[2]!='PATH':
    paths += list((root/'cargo-home/registry/cache').glob('*/'+fields[0]+'-'+fields[1]+'.crate'))
 else:
  line=(root/'reference-test-executable.sha256').read_text().strip()
  name=line[66:]
  paths.append(Path(name) if name.startswith('/') else root/name)
 for p in sorted(set(paths)):
  if not p.is_file(): raise RuntimeError(str(p))
  size=p.stat().st_size
  with p.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
  rel=str(p.relative_to(root))
  retained=size<=100000 and not rel.endswith('.bin') and not '/cache/' in rel and not rel.startswith('target/')
  compressed=p.name in ('source-integrity.txt','failed-run-integrity.txt','exported-source-after-check.txt','main.rs')
  data=None
  if retained or compressed:
   raw=p.read_bytes()
   data=base64.b64encode(gzip.compress(raw,compresslevel=9,mtime=0) if compressed else raw).decode()
  rows.append(dict(root=label,path=str(p),relative=rel,bytes=size,sha256=digest,
   retained=(label+'/'+rel+('.gz' if compressed else '')) if data is not None else None,
   encoding='gzip' if compressed else 'identity',data=data,
   reason='original bytes' if retained else ('lossless integrity manifest' if compressed else 'excluded large archive, binary, cache or full manifest; externally hash-bound')))
summary={}
for label,root in roots.items():
 names=('source-before.sha256','source-integrity.txt','committed-source-binding.txt','failed-run-before.sha256','failed-run-after.sha256','failed-run-integrity.txt') if label=='success' else ('exported-source-before.sha256','exported-source-after-check.txt')
 for name in names:
  data=(root/name).read_bytes()
  lines=data.decode().splitlines()
  summary[label+'/'+name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),lines=len(lines),all_ok=all(line.endswith(': OK') for line in lines) if name.endswith('.txt') else None)
 for name in ('source-before.sha256','exported-source-before.sha256'):
  if (root/name).exists():
   bindings={line[66:]:line[:64] for line in (root/name).read_text().splitlines()}
   selected=[row for row in rows if row['root']==label and row['relative'].startswith('src/')]
   if not all(bindings[row['relative'][4:]]==row['sha256'] for row in selected): raise RuntimeError('source binding')
   summary[label+'/selected-source-binding']=dict(files=len(selected),all_match=True)
print(json.dumps(dict(rows=rows,summary=summary)))
'''


def remote_snapshot() -> list:
    """Read only selected records, source bindings and cache archives over SSH."""
    result = subprocess.run(['ssh', 'carrack.patio51.com', 'python3 -'],
                            input=REMOTE, text=True, capture_output=True, check=True)
    parsed = json.loads(result.stdout)
    (ROOT/'preservation-summary.json').write_text(json.dumps(parsed['summary'], indent=2)+'\n')
    return parsed['rows']


def mac_snapshot() -> list:
    """Bind the original fixture qualifier without walking its target tree."""
    rows = []
    for path in sorted(MAC.iterdir()):
        if not path.is_file():
            continue
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        keep = path.stat().st_size <= 100000 and path.suffix != '.bin'
        compressed = path.name == 'main.rs'
        rows.append(dict(root='mac', path=str(path), relative=path.name,
                         bytes=path.stat().st_size, sha256=digest,
                         retained='mac/'+path.name+('.gz' if compressed else '') if keep else None,
                         encoding='gzip' if compressed else 'identity',
                         data=base64.b64encode(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0) if compressed else path.read_bytes()).decode() if keep else None,
                         reason='original bytes' if keep else 'excluded arithmetic array or full report'))
    return rows


def snapshot() -> list:
    return remote_snapshot() + mac_snapshot()


def metadata(rows: list) -> list:
    return [{key: value for key, value in row.items() if key != 'data'} for row in rows]


def collect() -> None:
    before = snapshot()
    for row in before:
        if row['retained'] is not None:
            destination = ROOT / row['retained']
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(base64.b64decode(row['data']))
    (ROOT/'inventory.json').write_text(json.dumps(metadata(before), indent=2)+'\n')
    (ROOT/'collection-before.json.gz').write_bytes(gzip.compress(json.dumps(metadata(before)).encode(), mtime=0))
    after = metadata(snapshot())
    (ROOT/'collection-after.json.gz').write_bytes(gzip.compress(json.dumps(after).encode(), mtime=0))
    if metadata(before) != after:
        raise SystemExit('FAIL: original inputs changed during collection')
    print(f'PASS: {len(before)} original files unchanged across collection')


if __name__ == '__main__':
    collect()
