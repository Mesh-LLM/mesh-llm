# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 snapshot.py REPO OUTPUT
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

repo = Path(sys.argv[1])
output = Path(sys.argv[2])
environment = {**os.environ, "GIT_MASTER": "1", "GIT_OPTIONAL_LOCKS": "0"}
head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=environment).decode().strip()
assert head == "98993c881d63709fbf1b5796edd7c01f00ffb422"
subprocess.run(["git", "archive", "--format=tar", f"--output={output / 'cleanHEAD-source.tar'}", head], cwd=repo, env=environment, check=True)
names = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=repo, env=environment).decode().split("\0")
with tarfile.open(output / "candidate-source.tar", "w") as archive:
    for name in sorted(set(names) - {""}):
        archive.add(repo / name, arcname=name, recursive=False)
manifests: dict[str, dict[str, str]] = {}
for side in ("cleanHEAD", "candidate"):
    manifest: dict[str, str] = {}
    with tarfile.open(output / f"{side}-source.tar") as archive:
        for member in archive:
            if member.isfile():
                stream = archive.extractfile(member)
                assert stream is not None
                with stream:
                    manifest[member.name] = hashlib.sha256(stream.read()).hexdigest()
            elif member.issym():
                manifest[member.name] = "symlink:" + member.linkname
    manifests[side] = manifest
    (output / f"{side}-inputs.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
left, right = manifests["cleanHEAD"], manifests["candidate"]
delta = {name: {"cleanHEAD": left.get(name), "candidate": right.get(name)} for name in sorted(left.keys() | right.keys()) if left.get(name) != right.get(name)}
assert len(delta) == 6, delta
(output / "source-delta.json").write_text(json.dumps(delta, indent=2) + "\n")
(output / "parent-head.txt").write_text(head + "\n")
print(json.dumps(delta, indent=2))
