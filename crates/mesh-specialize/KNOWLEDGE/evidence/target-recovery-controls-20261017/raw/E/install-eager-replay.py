# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 install-eager-replay.py NEW_ROOT
import hashlib
import json
from pathlib import Path
import sys

original = Path("/home/ndizazzo/dev/mesh/worktrees/target-recovery-20261017.r2ZjmM")
root = Path(sys.argv[1])
assert root.is_dir() and not list(root.iterdir())
manifest = json.loads((original / "manifest.json").read_text())
assert len(manifest) == 42
bindings = {name: hashlib.sha256((original / name).read_bytes()).hexdigest() for name in manifest}
assert bindings == manifest
bindings["manifest.json"] = hashlib.sha256((original / "manifest.json").read_bytes()).hexdigest()
(root / "original-before.json").write_text(json.dumps(bindings, indent=2) + "\n")
for name in ["check.py", "prompt.json", "tokens.csv", "prompt-binding.json", "provenance.json", "artifact-bindings.json", "head-manifest.json"]:
    (root / name).write_bytes((original / name).read_bytes())
invocation = json.loads((original / "depth1-auto.invocation.json").read_text())
assert invocation["derived_capacity"] == 108
assert len(json.loads((root / "prompt.json").read_text())) == 106
assert "MESH_SPECIALIZE_VERIFY_FUSED_GDN" not in invocation["env"]
for key in ["MESH_SPECIALIZE_DECODE_GRAPH", "MESH_SPECIALIZE_VERIFY_GRAPH"]:
    assert invocation["env"][key] == "auto"
    invocation["env"][key] = "off"
invocation["argv"][-1] = str(root / "depth1-off.json")
(root / "frozen-invocation.json").write_text(json.dumps(invocation, indent=2) + "\n")
source = (original / "run.py").read_text()
start = source.index('cells = [{')
end = source.index('owned: list[int]', start)
source = source[:start] + 'cells = [{"name": "depth1-off", "depth": 1, "graph": "off", "status": "NOTRUN"}]\n' + source[end:]
start = source.index('        env = {key: value for key, value in os.environ.items()')
end = source.index('        save(name + ".invocation.json"', start)
source = source[:start] + '''        frozen = json.loads((root / "frozen-invocation.json").read_text())
        env = frozen["env"]
        args = frozen["argv"]
        assert "MESH_SPECIALIZE_VERIFY_FUSED_GDN" not in env
''' + source[end:]
(root / "run.py").write_text(source)
(root / "journal.json").write_text(json.dumps({"scope": "exactly one depth1-off production workload", "original": str(original), "retain_all_receipts": True, "original_files_immutable": list(bindings)}, indent=2) + "\n")
print(root)
