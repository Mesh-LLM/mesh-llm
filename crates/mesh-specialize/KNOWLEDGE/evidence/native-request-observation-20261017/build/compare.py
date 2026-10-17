# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 compare.py ROOT
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
prior = Path("/home/ndizazzo/dev/mesh/worktrees/mtp-stack-mode-20261017.erALDt")
expected = json.loads((prior / "candidate-inputs.json").read_text())
actual = {str(path.relative_to(prior / "candidate")): hashlib.sha256(path.read_bytes()).hexdigest() for path in (prior / "candidate").rglob("*") if path.is_file() and "target" not in path.relative_to(prior / "candidate").parts}
binding_errors = [name for name in sorted(expected) if actual.get(name) != expected[name]]
assert not binding_errors, binding_errors
clean = json.loads((root / "cleanHEAD-inputs.json").read_text())
differences = [name for name in sorted(clean.keys() | actual.keys()) if clean.get(name) != actual.get(name)]
documentation_paths = [name for name in differences if name.endswith(".md")]
executable_inputs = [name for name in differences if name not in documentation_paths]
receipt = {"prior_root": str(prior), "binding_errors": binding_errors, "all_differences": differences, "explicit_documentation_paths_excluded": documentation_paths, "remaining_differences": executable_inputs, "reuse_control": not executable_inputs}
(root / "control-correspondence.json").write_text(json.dumps(receipt, indent=2) + "\n")
(root / "build-cleanHEAD").write_text("yes\n" if executable_inputs else "no\n")
print(json.dumps(receipt, indent=2))
