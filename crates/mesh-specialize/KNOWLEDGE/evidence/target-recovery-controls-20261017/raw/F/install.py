# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 install-fused.py NEW_ROOT
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
base = Path('/home/ndizazzo/dev/mesh/worktrees')
original = base / 'target-recovery-20261017.r2ZjmM'
eager = base / 'target-recovery-eager-20261017.5WSFKJ'
bundle = base / 'native-request-20261017.trou4P'
assert root.is_dir() and not list(root.iterdir())

def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

snapshots = {}
for label, receipt, count in [('original', original, 42), ('eager', eager, 47)]:
    manifest = json.loads((receipt / 'manifest.json').read_text())
    assert len(manifest) == count
    actual = {name: digest(receipt / name) for name in manifest}
    assert actual == manifest
    actual['manifest.json'] = digest(receipt / 'manifest.json')
    snapshots[label] = actual
assert snapshots['original'] == json.loads((eager / 'original-before.json').read_text())
assert snapshots['original'] == json.loads((eager / 'original-after.json').read_text())
assert snapshots['original']['depth1-auto.json'] == 'a29137b4c83a4348bc16955136705eca675ad30cad5b5e46eda3279c85a33288'
assert snapshots['eager']['depth1-off.json'] == '7a96b5ad7ce3b2a7e8cc686924c14433c2fe6492a2988659f0ce2dea72cd2de8'
(root / 'preservation-before.json').write_text(json.dumps(snapshots, indent=2)+'\n')
(root / 'journal.json').write_text(json.dumps({'scope':'one depth1 eager fused-on check, no retries', 'existing_receipts_read_only':[str(original),str(eager)], 'artifacts':'all new files retained in this receipt', 'cleanup':'only owned process groups; restore initially active services; health200 required'},indent=2)+'\n')
for name in ['check.py','prompt.json','tokens.csv','prompt-binding.json','provenance.json','artifact-bindings.json','head-manifest.json']:
    (root / name).write_bytes((eager / name).read_bytes())
for label, receipt, name in [('original',original,'depth1-auto.invocation.json'),('eager',eager,'depth1-off.invocation.json')]:
    (root / (label+'-invocation.json')).write_bytes((receipt / name).read_bytes())
invocation = json.loads((root / 'eager-invocation.json').read_text())
assert 'MESH_SPECIALIZE_VERIFY_FUSED_GDN' not in invocation['env']
assert invocation['env']['MESH_SPECIALIZE_DECODE_GRAPH'] == invocation['env']['MESH_SPECIALIZE_VERIFY_GRAPH'] == 'off'
assert invocation['env']['MESH_SPECIALIZE_KV_DTYPE'] == 'bf16'
assert invocation['derived_capacity'] == 108
assert len(json.loads((root / 'prompt.json').read_text())) == 106
assert invocation['argv'][6] == (root / 'tokens.csv').read_text()
invocation['env']['MESH_SPECIALIZE_VERIFY_FUSED_GDN'] = 'on'
invocation['argv'][-1] = str(root / 'depth1-fused.json')
(root / 'frozen-invocation.json').write_text(json.dumps(invocation,indent=2)+'\n')
source = (eager / 'run.py').read_text()
source = source.replace('depth1-off', 'depth1-fused')
source = source.replace('assert "MESH_SPECIALIZE_VERIFY_FUSED_GDN" not in env', 'assert env["MESH_SPECIALIZE_VERIFY_FUSED_GDN"] == "on"')
source = source.replace('healthy = False\n        for attempt', 'healthy = False\n        for attempt')
source = source.replace('        save("services-after.json",', '        healthy = healthy and all(item["rc"] == 0 for item in restored.values())\n        save("services-after.json",')
(root / 'run.py').write_text(source)
inputs = json.loads((bundle / 'candidate-inputs.json').read_text())
differences = [name for name, expected in inputs.items() if digest(bundle / 'candidate' / name) != expected]
assert not differences
(root / 'source-before.json').write_text(json.dumps({'manifest_path':str(bundle/'candidate-inputs.json'),'manifest_sha256':digest(bundle/'candidate-inputs.json'),'files':len(inputs),'differences':differences},indent=2)+'\n')
for name in ['gdn_fusion_schedule.rs','functions.rs','layers.rs']:
    path = bundle / 'candidate/crates/mesh-specialize/src/kernels/cuda/stream_forward' / name
    (root / ('source-'+name)).write_bytes(path.read_bytes())
for name in ['run.py','check.py','finalize.py']:
    if (root/name).exists():
        compile((root/name).read_text(),str(root/name),'exec')
manifest = {str(path.relative_to(root)):digest(path) for path in root.rglob('*') if path.is_file()}
(root/'prelaunch-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(root)
