import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parent
REMOTE = "/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3"
LIMIT = 2_000_000
REMOTE_CODE = r'''
import datetime, hashlib, io, json, pathlib, sys, tarfile
r = pathlib.Path("/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3")
files = list(p for p in r.iterdir() if p.is_file())
for name in ("qa-a", "qa-a-attempt-1-checker-diagnostic", "qa-a-attempt-2-rate-filter", "bundle", "fixtures", "tooling"):
    files.extend(p for p in (r/name).rglob("*") if p.is_file())
rows, copies = [], []
for p in sorted(files):
    rel = p.relative_to(r).as_posix()
    size = p.stat().st_size
    digest = hashlib.file_digest(p.open("rb"), "sha256").hexdigest()
    reason = None
    if "__pycache__" in p.parts:
        reason = "generated Python bytecode"
    elif rel.startswith("bundle/") and p.name != "hashes.txt":
        reason = "binary/PTX retained remotely; identity in provenance"
    elif rel.startswith("fixtures/"):
        reason = "parent fixtures retained remotely; QA fixtures copied"
    elif p.parent == r and size > 100000:
        reason = "large source archive, path listing, or setup transcript retained remotely"
    elif "raw" in p.parts and p.suffix == ".json" and "-off-1-bf16-" not in p.name:
        reason = "successful raw report retained remotely; checker receipts and postcheck copied"
    row = {"remote_path": str(p), "bytes": size, "sha256": digest,
           "local_path": "remote/" + rel if reason is None else None,
           "omission": reason}
    rows.append(row)
    if reason is None:
        copies.append((p, row))
metadata = {"host": "carrack.patio51.com", "remote_root": str(r),
    "collected_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "scope": "All root-level artifact files and complete qa-a*, bundle, fixtures, tooling trees. Expanded src and baseline-src build/source trees are not enumerated; source.tar and baseline-git.tar identify their input snapshots. Root __pycache__ is not evidence.",
    "files": rows}
manifest = (json.dumps(metadata, indent=2) + "\n").encode()
total = len(manifest) + sum(row["bytes"] for _, row in copies)
if total > 1700000:
    raise SystemExit("STOP: selected payload exceeds 1700000 bytes: " + str(total))
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
    info = tarfile.TarInfo("REMOTE-MANIFEST.json")
    info.size = len(manifest)
    archive.addfile(info, io.BytesIO(manifest))
    for p, row in copies:
        data = p.read_bytes()
        assert len(data) == row["bytes"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"], str(p)
        info = tarfile.TarInfo(row["local_path"])
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
'''


def main():
    if (ROOT / "REMOTE-MANIFEST.json").exists():
        raise SystemExit("Refusing to overwrite an existing collection")
    result = subprocess.run(
        ["ssh", "carrack.patio51.com", "python3 -"],
        input=REMOTE_CODE.encode(), capture_output=True, check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(result.stdout), mode="r:") as archive:
        members = archive.getmembers()
        total = sum(member.size for member in members)
        existing = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        if total + existing > LIMIT:
            raise SystemExit(f"STOP: package exceeds {LIMIT} bytes")
        for member in members:
            destination = ROOT / member.name
            if not member.isfile() or not destination.resolve().is_relative_to(ROOT):
                raise SystemExit("Unsafe archive member: " + member.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as output:
                output.write(archive.extractfile(member).read())
    manifest = json.loads((ROOT / "REMOTE-MANIFEST.json").read_text())
    for row in manifest["files"]:
        if row["local_path"]:
            data = (ROOT / row["local_path"]).read_bytes()
            assert len(data) == row["bytes"]
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
    print(f"Verified {sum(bool(row['local_path']) for row in manifest['files'])} copied remote files; payload {total} bytes")


if __name__ == "__main__":
    main()
