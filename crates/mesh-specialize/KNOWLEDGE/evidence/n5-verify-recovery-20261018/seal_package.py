# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B seal_package.py. Owned local package only, no originals.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def manifest() -> None:
    files={}
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and path!=ROOT/'manifest.json':
            raw=path.read_bytes()
            files[path.relative_to(ROOT).as_posix()]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    (ROOT/'manifest.json').write_text(json.dumps({'schema':1,'files':files},indent=2)+'\n')


def main() -> None:
    attempt=1+len(list(ROOT.glob('validation-attempt-*.json')))
    syntax=[]
    for name in ['collect.py','collect_runner.py','verify.py','test_verify.py','seal_package.py']:
        path=ROOT/name
        compile(path.read_bytes(),str(path),'exec')
        syntax.append(name)
    (ROOT/f'syntax-{attempt:02}.json').write_text(json.dumps({'compiled_without_writes':syntax,'lsp':'unavailable; no installation attempted','comments':'PEP723 metadata and usage safety instructions required; collector docstring documents no archived execution'})+'\n')
    manifest()
    exits={}
    for name in ['verify.py','test_verify.py']:
        result=subprocess.run([sys.executable,'-B',str(ROOT/name)],capture_output=True,check=False)
        (ROOT/f'validation-{attempt:02}-{name}.log').write_bytes(result.stdout+result.stderr)
        exits[name]=result.returncode
        manifest()
        if result.returncode:
            break
    (ROOT/f'validation-attempt-{attempt:02}.json').write_text(json.dumps(exits)+'\n')
    manifest()
    print(json.dumps(exits))
    if any(exits.values()):
        sys.exit(1)
    result=subprocess.run([sys.executable,'-B',str(ROOT/'verify.py')],check=False)
    if result.returncode:
        sys.exit(result.returncode)
    for path in sorted(ROOT.rglob('*'),reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    ROOT.chmod(0o555)
    files=[path for path in ROOT.rglob('*') if path.is_file()]
    inventory=json.loads((ROOT/'inventory.json').read_bytes())
    print(json.dumps({'path':str(ROOT),'logical_bytes':sum(path.stat().st_size for path in files),'files':len(files),'manifest_sha256':hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest(),'originals':len(inventory['entries']),'retained_originals':sum(entry['retained'] for entry in inventory['entries']),'omitted_originals':sum(not entry['retained'] for entry in inventory['entries'])}))


if __name__=='__main__':
    main()
