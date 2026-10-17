# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B collect.py. Collection only; never executes archived scripts.
"""Read immutable remote receipts and bind exclusions without copying build trees."""
from __future__ import annotations

import hashlib
import gzip
import json
from pathlib import Path
import subprocess
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
HOST: Final = "carrack.patio51.com"
R: Final = "/home/ndizazzo/dev/mesh/worktrees/suffix-causality-observation-20261017.MwlMc8"
B: Final = "/home/ndizazzo/dev/mesh/worktrees/suffix-causality-20261017.9Y5sJp"
REMOTE: Final = '''
from pathlib import Path
import hashlib,json
r,b=Path(R),Path(B)
paths={p for root in [r,b] for p in root.iterdir() if p.is_file()}
sources=json.loads((r/'source-bindings.json').read_bytes())
paths.update(b/'src'/p for p in sources)
paths.update(Path(p) for p in json.loads((r/'artifact-bindings.json').read_bytes()))
prior=r.parent/'normalization-observation-20261017.5rdDoQ'
paths.update(prior/p for p in ['depth1-off.json','depth1-off.invocation.json','strict-check.json','strict-check-exit.json','workload-exit.json','receipt.sha256'])
rows=[]
for p in sorted(paths):
    with p.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    rows.append({'remote':str(p),'bytes':p.stat().st_size,'sha256':sha})
before=json.loads((r/'preservation-before.json').read_bytes())
after=json.loads((r/'preservation-after.json').read_bytes())
final=json.loads((r/'final-preservation.json').read_bytes())
local_before=json.loads((r/'local-full-before.json').read_bytes())
local_after=json.loads((r/'local-full-after.json').read_bytes())
report=json.loads((r/'depth1-off.json').read_bytes())
data=report['layer00_diagnostic']['report']
rec=data['recurrence_operands']['report']
suffix=rec['suffix_causality_control']
endpoints={key:value for key,value in suffix.items() if 'endpoint' in key or key in ['G_tokens','W_verify_input_depth1_accepted0','stage','status','prepared_prefix_failures','downstream_prefix_failures']}
endpoints['G_endpoints']=rec['endpoints']
print(json.dumps({'entries':rows,'preservation':{'before_after_equal':before==after,'final_hashes_equal':before==final['hashes'],'files':len(before),'final_passed':final['passed'],'local_before_after_equal':local_before==local_after,'local_files':len(local_before)},'endpoints':endpoints}))
'''


def snapshot() -> bytes:
    return subprocess.run(
        ["ssh", HOST, "python3 -B -"],
        input=(f"R={R!r}\nB={B!r}\n" + REMOTE).encode(),
        capture_output=True, check=True, timeout=600,
    ).stdout


def collect() -> None:
    if (ROOT / "inventory.json").exists():
        raise SystemExit("Refusing to overwrite an existing collection")
    before = snapshot()
    state = json.loads(before)
    receipt = {key: value for key, value in state.items() if key != "endpoints"}
    (ROOT / "remote-before.json").write_text(json.dumps(receipt, indent=2) + "\n")
    for entry in state["entries"]:
        remote = Path(entry["remote"])
        local = None
        if entry["bytes"] <= 150000:
            if remote.parent == Path(R):
                local = "originals/R/" + remote.name
            elif remote.parent == Path(B):
                local = "originals/B/" + remote.name
            elif remote.is_relative_to(Path(B) / "src"):
                local = "sources/" + str(remote.relative_to(Path(B) / "src"))
            elif remote.parent.name == "normalization-observation-20261017.5rdDoQ":
                local = "originals/prior/" + remote.name
        entry["local"] = local
        entry["reason"] = "Exact original receipt/source copy" if local else "Remote retained; exceeds lean package budget, no truncation or substitution"
        if local:
            target = ROOT / local
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["scp", "-q", HOST + ":" + str(remote), str(target)], check=True)
            raw = target.read_bytes()
            if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise SystemExit("Copy mismatch: " + local)
    after = snapshot()
    after_state = json.loads(after)
    (ROOT / "remote-after.json").write_text(json.dumps(
        {key: value for key, value in after_state.items() if key != "endpoints"}, indent=2) + "\n")
    if before != after:
        raise SystemExit("Remote preservation mismatch")
    inventory = {"host": HOST, "roots": {"R": R, "B": B}, "independent_review": "PENDING",
                 "scope": "Every R and B top-level regular file, nine bound diagnostic sources, three artifacts, and six prior control receipts. Nested generated source/build trees excluded as trees; source.tar/head.tar bind snapshots. No per-file inventory claim for generated trees.",
                 "entries": state["entries"], "preservation": state["preservation"],
                 "raw_arrays_recomputed_locally": False}
    (ROOT / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    endpoint_bytes = (json.dumps(state["endpoints"], indent=2) + "\n").encode()
    (ROOT / "derived-endpoints.json.gz").write_bytes(gzip.compress(endpoint_bytes, mtime=0))


if __name__ == "__main__":
    collect()
