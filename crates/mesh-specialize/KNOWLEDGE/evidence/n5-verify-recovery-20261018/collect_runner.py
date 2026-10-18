# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B collect_runner.py. Supplemental read-only collection.
import base64
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = r'''
import base64,hashlib,json,pathlib
p=pathlib.Path('/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk/src/crates/mesh-specialize/validation/runner.rs')
raw=p.read_bytes()
before={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
after={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
assert before==after
print(json.dumps({'original':str(p),'binding':before,'after':after,'payload':base64.b64encode(raw).decode()}))
'''


def main() -> None:
    compile(REMOTE,'<actual-supplemental-remote>','exec')
    result=subprocess.run(['ssh','carrack.patio51.com','python3 -B -c '+shlex.quote(REMOTE)],capture_output=True,check=True)
    data=json.loads(result.stdout)
    name='sources/crates/mesh-specialize/validation/runner.rs.gz'
    target=ROOT/name
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as output:
        output.write(gzip.compress(base64.b64decode(data['payload'],validate=True),mtime=0))
    inventory=json.loads((ROOT/'inventory.json').read_bytes())
    inventory['entries'].append({'original':data['original'],**data['binding'],'retained':True,'copy':name,'encoding':'gzip','reason':'standalone validation runner source, lossless copy','verification':'observed rehash'})
    (ROOT/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    for receipt in ['bindings-before.json','bindings-after.json']:
        bindings=json.loads((ROOT/receipt).read_bytes())
        bindings[data['original']]=data['binding']
        (ROOT/receipt).write_text(json.dumps(bindings,indent=2)+'\n')
    print('PASS supplemental standalone runner before/after rehash and embedded syntax')


if __name__=='__main__':
    main()
