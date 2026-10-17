# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 p6-setup.py ROOT
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
prior = Path('/home/ndizazzo/dev/mesh/worktrees/mtp-stack-args-20261017.Pi7Phu')
old = Path('/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql')
relative = Path('crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/bench.rs')
patch = root / 'common.patch'
assert hashlib.sha256(patch.read_bytes()).hexdigest() == '37eef60df5545a2170cea412dd24274d27e53f48337e872efd6bdb73c96b7e50'
for side, original in [('baseline', old), ('candidate', prior)]:
    dest = root / side
    shutil.copytree(original / 'src', dest, ignore=shutil.ignore_patterns('target', '.git'))
    manifest = prior / ('candidate-files.sha256' if side == 'candidate' else 'baseline-inputs.sha256')
    subprocess.run(['sha256sum', '-c', str(manifest)], cwd=dest, stdout=(root / f'{side}-original-binding.log').open('w'), check=True)
    assert hashlib.sha256((dest / relative).read_bytes()).hexdigest() == '3442f5956d97c1cd9ffcb5d86d19cbd2a466855431606026fb81f0b97e33638b'
    subprocess.run(['patch', '-p1', '--fuzz=0', '-i', str(patch)], cwd=dest, check=True)
    assert hashlib.sha256((dest / relative).read_bytes()).hexdigest() == '671cd952ce99acefe5df2204a3355846a3b19d0cc9caf8142ad6ed2b8ad9de0c'
    files = {str(path.relative_to(dest)): hashlib.sha256(path.read_bytes()).hexdigest() for path in dest.rglob('*') if path.is_file()}
    (root / f'{side}-inputs.json').write_text(json.dumps(files, sort_keys=True, indent=2))
    subprocess.run(['tar', 'cf', str(root / f'{side}-source.tar'), '.'], cwd=dest, check=True)
    (root / f'{side}-bundle').mkdir()
left = json.loads((root / 'baseline-inputs.json').read_text())
right = json.loads((root / 'candidate-inputs.json').read_text())
changes = [name for name in sorted(left.keys() | right.keys()) if left.get(name) != right.get(name)]
code = [name for name in changes if not ('/KNOWLEDGE/' in name or name.endswith('.md'))]
assert code == sorted(['crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/activation.rs', 'crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/activation/launch_args.rs', 'crates/mesh-specialize/src/lib.rs']), code
(root / 'source-delta.json').write_text(json.dumps({'all_differences': changes, 'executable_differences': code, 'common_report_sha256': right[str(relative)]}, indent=2))
shutil.copytree(prior / 'tooling', root / 'tooling')
shutil.copytree(prior / 'src/target', root / 'target', copy_function=shutil.copy2)
print(root)
