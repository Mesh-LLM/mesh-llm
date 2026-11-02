#!/usr/bin/env bash
# Measure one retained qualification directory. Run with bash on the evidence host.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    printf '%s\n' 'usage: bash qualification-storage-measure.sh EVIDENCE_DIRECTORY'
    exit 2
fi

python3 - "$1" <<'PY'
import hashlib
import json
import os
import re
import stat
import sys

CHUNK = 512 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")
CHUNK_NAME = re.compile(r"([0-9a-f]{64})-chunk\Z")
MANIFEST_NAME = re.compile(r"([0-9a-f]{64})-manifest\.json\Z")
CASE_NAME = re.compile(r"case-[0-9]{4,}\.json\Z")
warnings = []
files = {}
stores = set()
seen = set()
totals = {"allocated_bytes": 0, "apparent_bytes": 0, "objects": 0}


def warn(message):
    warnings.append(message)


def account(st):
    key = (st.st_dev, st.st_ino)
    if key not in seen:
        seen.add(key)
        totals["allocated_bytes"] += st.st_blocks * 512
        totals["apparent_bytes"] += st.st_size
        totals["objects"] += 1


def scan(root):
    root_st = os.lstat(root)
    if not stat.S_ISDIR(root_st.st_mode) or stat.S_ISLNK(root_st.st_mode):
        raise ValueError("evidence path must be a real directory, not a symlink")
    device = root_st.st_dev
    pending = [(root, root_st)]
    while pending:
        directory, st = pending.pop()
        account(st)
        if os.path.basename(directory) == "state-bytes":
            stores.add(directory)
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = entry.path
                    try:
                        item = entry.stat(follow_symlinks=False)
                        if item.st_dev != device:
                            warn("skipped different filesystem: " + path)
                        elif stat.S_ISDIR(item.st_mode):
                            pending.append((path, item))
                        elif stat.S_ISREG(item.st_mode):
                            account(item)
                            files[path] = item
                        else:
                            account(item)
                            warn("skipped symlink or special file: " + path)
                    except OSError as error:
                        warn("cannot stat " + path + ": " + str(error))
        except OSError as error:
            warn("cannot scan " + directory + ": " + str(error))


def read_json(path, limit):
    st = files.get(path)
    if st is None or st.st_size > limit:
        raise ValueError("missing, non-regular, or oversized file: " + path)
    # O_NOFOLLOW prevents a replaced final component from redirecting the read.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        current = os.fstat(source.fileno())
        if (current.st_dev, current.st_ino, current.st_size) != (st.st_dev, st.st_ino, st.st_size):
            raise ValueError("file changed during scan: " + path)
        data = source.read(limit + 1)
    if len(data) != st.st_size:
        raise ValueError("file changed during read: " + path)
    return data, json.loads(data)


def store_inventory():
    chunks = {}
    manifests = {}
    chunk_inodes = set()
    manifest_inodes = set()
    result = {"chunk_files": 0, "chunk_apparent_bytes": 0,
              "chunk_allocated_bytes": 0, "chunk_distinct_hashes": 0,
              "manifest_files": 0, "manifest_bytes": 0,
              "manifest_allocated_bytes": 0}
    hashes = set()
    for path, st in files.items():
        if os.path.dirname(path) not in stores:
            continue
        name = os.path.basename(path)
        chunk = CHUNK_NAME.fullmatch(name)
        manifest = MANIFEST_NAME.fullmatch(name)
        inode = (st.st_dev, st.st_ino)
        if chunk:
            chunks[path] = st
            hashes.add(chunk.group(1))
            if inode not in chunk_inodes:
                chunk_inodes.add(inode)
                result["chunk_files"] += 1
                result["chunk_apparent_bytes"] += st.st_size
                result["chunk_allocated_bytes"] += st.st_blocks * 512
        elif manifest:
            manifests[path] = st
            if inode not in manifest_inodes:
                manifest_inodes.add(inode)
                result["manifest_files"] += 1
                result["manifest_bytes"] += st.st_size
                result["manifest_allocated_bytes"] += st.st_blocks * 512
        else:
            warn("unrecognized file in state-bytes: " + path)
    result["chunk_distinct_hashes"] = len(hashes)
    return result, chunks, manifests


def blobs_in_state(state):
    if not isinstance(state, dict) or not isinstance(state.get("regions"), list):
        raise ValueError("invalid state regions")
    for region in state["regions"]:
        if not isinstance(region, dict) or "data" not in region:
            raise ValueError("invalid state region")
        yield region["data"]


def trial_blobs(trial):
    if not isinstance(trial, dict) or not isinstance(trial.get("boundaries"), list):
        raise ValueError("invalid trial boundaries")
    for boundary in trial["boundaries"]:
        if not isinstance(boundary, dict):
            raise ValueError("invalid boundary")
        yield from blobs_in_state(boundary.get("target"))
        if boundary.get("draft") is not None:
            yield from blobs_in_state(boundary["draft"])
        if "hidden" not in boundary or "terminal_logits" not in boundary:
            raise ValueError("missing boundary blobs")
        yield boundary["hidden"]
        if boundary["terminal_logits"] is not None:
            yield boundary["terminal_logits"]
    if "continuation" not in trial:
        raise ValueError("missing continuation")
    continuation = trial["continuation"]
    if continuation is not None:
        if not isinstance(continuation, dict):
            raise ValueError("invalid continuation")
        yield from blobs_in_state(continuation.get("target"))
        yield from blobs_in_state(continuation.get("draft"))


def measure_case(path, chunks, manifests):
    _, report = read_json(path, 64 * 1024 * 1024)
    if not isinstance(report, dict) or report.get("schema") != "prefill-boundary-v2":
        raise ValueError("unsupported case schema")
    if type(report.get("all_passed")) is not bool:
        raise ValueError("case has no finished verdict")
    store = os.path.join(os.path.dirname(path), "state-bytes")
    if store not in stores:
        raise ValueError("case has no local state-bytes directory")
    logical = 0
    referenced = {}
    blob_count = 0
    for arm in ("run", "skip"):
        for blob in trial_blobs(report.get(arm)):
            if (not isinstance(blob, dict) or set(blob) != {"path", "bytes", "sha256"}
                    or not isinstance(blob["path"], str) or type(blob["bytes"]) is not int
                    or blob["bytes"] < 0 or not isinstance(blob["sha256"], str)
                    or not HEX.fullmatch(blob["sha256"])):
                raise ValueError("invalid blob descriptor")
            manifest_path = os.path.abspath(blob["path"])
            if os.path.dirname(manifest_path) != store or manifest_path not in manifests:
                raise ValueError("manifest reference outside local store or missing: " + blob["path"])
            data, entries = read_json(manifest_path, 1024 * 1024)
            expected = MANIFEST_NAME.fullmatch(os.path.basename(manifest_path)).group(1)
            if hashlib.sha256(data).hexdigest() != expected or not isinstance(entries, list):
                raise ValueError("invalid manifest digest or schema: " + manifest_path)
            extent = 0
            for index, entry in enumerate(entries):
                if (not isinstance(entry, dict) or set(entry) != {"bytes", "sha256"}
                        or type(entry["bytes"]) is not int or not 0 < entry["bytes"] <= CHUNK
                        or (index + 1 < len(entries) and entry["bytes"] != CHUNK)
                        or not isinstance(entry["sha256"], str) or not HEX.fullmatch(entry["sha256"])):
                    raise ValueError("invalid chunk descriptor: " + manifest_path)
                chunk_path = os.path.join(store, entry["sha256"] + "-chunk")
                st = chunks.get(chunk_path)
                if st is None or st.st_size != entry["bytes"]:
                    raise ValueError("missing chunk or extent mismatch: " + chunk_path)
                referenced[(st.st_dev, st.st_ino)] = st
                extent += entry["bytes"]
            if extent != blob["bytes"]:
                raise ValueError("blob extent mismatch: " + manifest_path)
            logical += extent
            blob_count += 1
    if blob_count == 0:
        raise ValueError("case has no referenced snapshots")
    return {"case": path, "all_passed": report["all_passed"],
            "blob_references": blob_count, "referenced_logical_bytes": logical,
            "unique_referenced_chunk_files": len(referenced),
            "unique_referenced_chunk_apparent_bytes": sum(st.st_size for st in referenced.values()),
            "unique_referenced_chunk_allocated_bytes": sum(st.st_blocks * 512 for st in referenced.values())}


def main():
    root = os.path.abspath(sys.argv[1])
    try:
        # Reject symlinks in the argument path as well as within the tree.
        current = os.path.sep
        for component in root.strip(os.path.sep).split(os.path.sep):
            if component:
                current = os.path.join(current, component)
                if stat.S_ISLNK(os.lstat(current).st_mode):
                    raise ValueError("symlink in evidence path: " + current)
        scan(root)
    except (OSError, ValueError) as error:
        print(json.dumps({"status": "incomplete", "error": str(error)}))
        return 2
    inventory, chunks, manifests = store_inventory()
    cases = []
    case_paths = sorted(path for path in files if CASE_NAME.fullmatch(os.path.basename(path)))
    for path in case_paths:
        try:
            cases.append(measure_case(path, chunks, manifests))
        except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as error:
            warn("case incomplete " + path + ": " + str(error))
    if not stores:
        warn("no state-bytes directory found")
    if not cases:
        warn("no finished measurable cases found")
    result = {"status": "incomplete" if warnings else "measured",
              "evidence_directory": root, "totals": totals,
              "state_bytes_directories": len(stores), "snapshots": inventory,
              "cases": cases, "warnings": warnings,
              "limitations": ["Point-in-time metadata estimate, not a 406-row fit prediction; quiesce writers for a stable result.",
                              "Allocated bytes use st_blocks times 512; hardlinks counted once per total or case, filesystem compression/reflinks may share blocks invisibly.",
                              "Chunk names and sizes are checked, not chunk contents or full-blob hashes; this is not replay validation.",
                              "Per-case unique bytes include only referenced chunk files, not manifests or other output; shared chunks appear in each referencing case."]}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 2 if warnings else 0


sys.exit(main())
PY
