#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B collect.py. Read-only SSH; writes only beside this file.
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
RUN = "/home/ndizazzo/dev/mesh/worktrees/same-verify-observation-20261018.PJdhdM"
BUILD = "/home/ndizazzo/dev/mesh/worktrees/same-verify-recovery-20261018.qRl47J"
REMOTE = r'''
import base64, hashlib, json, pathlib, re
roots = [pathlib.Path(%r), pathlib.Path(%r)]
entries = []
copies = {}
for label, root in zip(["run", "build"], roots):
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.is_symlink():
            continue
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        keep = len(raw) < 1000000 and p.name not in ["paths.nul"]
        target = label + "/" + p.name
        entries.append({"original":str(p), "bytes":len(raw), "sha256":sha,
                        "retained":keep, "copy":target if keep else None,
                        "reason":"exact receipt" if keep else "oversized original; hash-bound omission, no numerical replay"})
        if keep:
            copies[target] = base64.b64encode(raw).decode()
report_path = roots[0] / "depth1-off.json"
raw = report_path.read_bytes()
text = raw.decode()
report = json.loads(text)
start = re.search(r'"same_verify_recovery"\s*:\s*', text).end()
gate, end = json.JSONDecoder().raw_decode(text[start:])
copies["derived/gate.json"] = base64.b64encode(text[start:start+end].encode()).decode()
summary = {k:v for k,v in report.items() if k not in ["same_verify_recovery", "layer00_diagnostic"]}
copies["derived/legacy-and-inputs.json"] = base64.b64encode((json.dumps(summary, indent=2, allow_nan=False)+"\n").encode()).decode()
for p in [roots[1]/"bundle/xtask", roots[1]/"bundle/probes.ptx"]:
    raw_artifact = p.read_bytes()
    entries.append({"original":str(p), "bytes":len(raw_artifact), "sha256":hashlib.sha256(raw_artifact).hexdigest(), "retained":False, "copy":None, "reason":"binary/PTX bound by artifact-bindings.json; not copied"})
prior = roots[0].parent / "suffix-causality-observation-20261017.MwlMc8/depth1-off.json"
prior_raw = prior.read_bytes()
entries.append({"original":str(prior), "bytes":len(prior_raw), "sha256":hashlib.sha256(prior_raw).hexdigest(), "retained":False, "copy":None, "reason":"prior full report omitted; exact-prior-differences receipt retained"})
print(json.dumps({"entries":entries,"copies":copies,"report_sha256":hashlib.sha256(raw).hexdigest(),"report_bytes":len(raw)}))
'''


def main() -> None:
    """Collect immutable originals without executing their archived scripts."""
    result = subprocess.run(["ssh", "carrack.patio51.com", "python3 -c " + __import__("shlex").quote(REMOTE % (RUN, BUILD))], check=True, capture_output=True)
    bundle = json.loads(result.stdout)
    entries = bundle["entries"]
    for target, encoded in bundle["copies"].items():
        raw = base64.b64decode(encoded, validate=True)
        compressed = len(raw) > 20000 and not target.startswith("derived/")
        path = ROOT / (target + ".gz" if compressed else target)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(gzip.compress(raw, mtime=0) if compressed else raw)
        for entry in entries:
            if entry["copy"] == target:
                entry["copy"] = path.relative_to(ROOT).as_posix()
                entry["encoding"] = "gzip" if compressed else "identity"
    bindings = json.loads((ROOT / "run/source-bindings.json").read_bytes())
    repo = ROOT.parents[4]
    for name, expected in bindings.items():
        path = repo / name
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise RuntimeError((name, expected, actual))
        target = "sources/" + name + (".gz" if name.endswith(".rs") else "")
        destination = ROOT / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as output:
            output.write(gzip.compress(raw, mtime=0) if name.endswith(".rs") else raw)
        entries.append({"original":str(path), "bytes":len(raw), "sha256":actual, "retained":True, "copy":target, "encoding":"gzip" if name.endswith(".rs") else "identity", "reason":"current local source matches frozen remote source binding"})
    inventory = {"schema":1,"review":"PENDING","host":"carrack.patio51.com","entries":entries,
                 "boundary":"All immediate regular files of the two named roots, two bundle artifacts, prior report, and bound current local sources. No recursion into src, baseline, baseline-pristine, baseline-target, tooling, bundle or generated caches/targets. Source archives and original manifests bind those trees; their contents are not independently inventoried here.",
                 "derived":{"gate":"exact raw JSON value of /same_verify_recovery; DERIVED extract, not original full-array evidence","legacy":"all top-level fields except /same_verify_recovery and /layer00_diagnostic; reserialized DERIVED","original":RUN+"/depth1-off.json","sha256":bundle["report_sha256"],"bytes":bundle["report_bytes"]}}
    with (ROOT / "inventory.json").open("x") as output:
        json.dump(inventory, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({"originals":len(entries),"files":len(list(ROOT.rglob("*.*"))),"bytes":sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())}))


if __name__ == "__main__":
    main()
