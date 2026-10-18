# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B collect.py before|after (read-only remote capture).
"""Collect original bytes once, then independently rehash originals without running them."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[4]
REMOTE = "/home/ndizazzo/dev/mesh/worktrees/m5-admission-20261018.0v2KtJ"
BUILD = "/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk"
SOURCE_NAMES = (
    "tools/xtask/src/specialize/model_score.rs",
    "crates/mesh-specialize/src/kernels/cuda/resident_model_score.rs",
    "crates/mesh-specialize/src/kernels/cuda/resident_model_score/verify.rs",
    "crates/mesh-specialize/src/kernels/cuda/resident_model_score/stream.rs",
    "crates/mesh-specialize/src/engine/teacher_scoring.rs",
)
REMOTE_CODE = r'''
import base64, hashlib, json, os, sys
from pathlib import Path
root, build = Path(sys.argv[1]), Path(sys.argv[2])
copy = sys.argv[3] == 'before'
sources_to_copy = json.loads(sys.argv[4])
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
def item(path, content=False):
    assert path.is_absolute() and not path.is_symlink() and path.is_file(), str(path)
    value = dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path))
    if copy and content:
        value['base64'] = base64.b64encode(path.read_bytes()).decode('ascii')
    return value
originals = [item(p, True) for p in sorted(root.rglob('*')) if p.is_file()]
assert not any(p.is_symlink() for p in root.rglob('*'))
expected = json.loads((root/'source.expected.json').read_text())
sources = [item(build/'src'/name, name in sources_to_copy) for name in expected]
inputs = [item(Path(name)) for name in json.loads((root/'inputs.before.json').read_text())]
provenance = [item(build/name, True) for name in ('HEAD', 'bundle.sha256', 'build.sh', 'toolchain.txt', 'execution.env', 'inputs.sha256')]
excluded = [item(build/name) for name in ('bundle.tar.gz', 'baseline.tar.gz', 'candidate.tar.gz', 'receipts.tar.gz')]
print(json.dumps(dict(originals=originals, sources=sources, inputs=inputs, provenance=provenance, excluded=excluded), sort_keys=True))
'''


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(name: str, value) -> None:
    (ROOT / name).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def local_head() -> str:
    gitdir = REPO / ".git"
    if gitdir.is_file():
        gitdir = (REPO / gitdir.read_text().strip().removeprefix("gitdir: ")).resolve()
    head = (gitdir / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head.removeprefix("ref: ")
        common = gitdir
        if (gitdir / "commondir").exists():
            common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
        if (common / ref).exists():
            return (common / ref).read_text().strip()
        return next(line.split()[0] for line in (common / "packed-refs").read_text().splitlines()
                    if line.endswith(" " + ref))
    return head


def main() -> None:
    phase = sys.argv[1]
    assert phase in ("before", "after")
    assert not (ROOT / f"inventory.{phase}.json.gz").exists()
    compile(REMOTE_CODE, "collect.py:REMOTE_CODE", "exec")
    command = ["ssh", "carrack.patio51.com", "python3", "-", REMOTE, BUILD, phase,
               "'" + json.dumps(SOURCE_NAMES) + "'"]
    result = subprocess.run(command, input=REMOTE_CODE, text=True, capture_output=True, check=True)
    capture = json.loads(result.stdout)
    bindings = []
    for category, entries in capture.items():
        for entry in entries:
            encoded = entry.pop("base64", None)
            if encoded is not None:
                data = base64.b64decode(encoded, validate=True)
                assert len(data) == entry["bytes"] and sha(data) == entry["sha256"]
                prefix = {"originals": REMOTE, "sources": BUILD + "/src", "provenance": BUILD}[category]
                relative = str(Path(entry["path"]).relative_to(prefix))
                destination = Path(category) / relative
                compressed = relative.startswith("source.") or category == "sources"
                if compressed:
                    destination = Path(str(destination) + ".gz")
                    data = gzip.compress(data, mtime=0)
                target = ROOT / destination
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
                bindings.append(dict(entry, stored=str(destination), gzip=compressed))
    local = []
    for entry in capture["sources"]:
        relative = Path(entry["path"]).relative_to(BUILD + "/src")
        path = REPO / relative
        data = path.read_bytes()
        local.append(dict(path=str(path), bytes=len(data), sha256=sha(data)))
        assert sha(data) == entry["sha256"], str(relative)
    capture["local_sources"] = local
    capture["local_head"] = local_head()
    assert capture["local_head"].startswith("09c6a4283")
    data = json.dumps(capture, sort_keys=True, indent=2).encode() + b"\n"
    (ROOT / f"inventory.{phase}.json.gz").write_bytes(gzip.compress(data, mtime=0))
    if phase == "before":
        save("bindings.json", bindings)
        exclusions = []
        for category in ("inputs", "excluded", "sources"):
            for entry in capture[category]:
                if not any(binding["path"] == entry["path"] for binding in bindings):
                    exclusions.append(dict(entry, reason={"inputs": "External binary/PTX/model/corpus: hash-bound, not copied",
                        "excluded": "Prior build archive: hash-bound, not copied",
                        "sources": "Maintained source: equality inventory retained; giant source/build trees not copied"}[category]))
        save("excluded-originals.json", exclusions)
    else:
        before = json.loads(gzip.decompress((ROOT / "inventory.before.json.gz").read_bytes()))
        assert before == capture, "original/source/input inventory changed during collection"
    print(json.dumps(dict(phase=phase, originals=len(capture["originals"]),
                         sources=len(local), head=capture["local_head"], remote_exit=result.returncode)))


if __name__ == "__main__":
    main()
