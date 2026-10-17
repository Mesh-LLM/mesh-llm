# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 suffix-local.py. Hashes existing local source only.
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent
LOCAL = Path('/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime')
manifest = dict(line.split('  ',1)[::-1] for line in (ROOT/'suffix-source-before.sha256').read_text().splitlines())
owned = dict(line.split('  ',1)[::-1] for line in (ROOT/'suffix-owned.sha256').read_text().splitlines())
actual = {}
for name in manifest:
    with (LOCAL/name).open('rb') as stream:
        actual[name] = hashlib.file_digest(stream,'sha256').hexdigest()
assert actual == manifest, [name for name in actual if actual[name] != manifest[name]]
assert len(owned) == 9 and all(actual[name] == value for name,value in owned.items())
(ROOT/'local-full-before.json').write_text(json.dumps(actual,indent=2)+'\n')
(ROOT/'local-diagnostic-sources.json').write_text(json.dumps(owned,indent=2)+'\n')
print('Verified',len(actual),'full source files and',len(owned),'owned paths')
