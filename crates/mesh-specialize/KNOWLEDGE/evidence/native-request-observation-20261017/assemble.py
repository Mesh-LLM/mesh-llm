#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: ssh carrack.patio51.com python3 -B - < assemble.py
# Collection provenance only. Do not rerun against an existing package.
from __future__ import annotations

import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


def main() -> None:
    """Read original receipts and emit a bounded tar stream, without remote writes."""
    build = Path('/home/ndizazzo/dev/mesh/worktrees/native-request-20261017.trou4P')
    live = build / 'native-qa-a'
    archive = Path('/tmp/native-request-archive-20261017.cE4eTm')
    selected: dict[Path, str] = {}
    for path in build.iterdir():
        if path.is_file() and path.stat().st_size < 200000:
            selected[path] = 'build/' + path.name
    for path in live.rglob('*'):
        if not path.is_file():
            continue
        relative = str(path.relative_to(live))
        if relative.startswith(('originals/', 'collector/', 'tools/')):
            continue
        if relative in ('frozen/matched-prompts.json', 'frozen/ninfer-plan.json'):
            continue
        if path.stat().st_size > 40000 and relative.startswith('raw/'):
            if path.name not in ('identity-off-candidate.json', 'identity-mtp4-candidate.json',
                                 'trial-pg19-512-rep1.json'):
                continue
        selected[path] = 'live/' + relative
    source_names = ('serve/generation_service.cpp', 'serve/request_log.cpp',
                    'runtime/contract/timing.h', 'runtime/engine/request_record.h')
    for name in source_names:
        selected[live / 'originals/ninfer-src' / name] = 'source/ninfer/' + name
    for side in ('candidate', 'cleanHEAD'):
        for suffix in ('resident_model_bench/speculation.rs', 'stream_forward/speculation/bench.rs'):
            selected[live / 'originals' / side / suffix] = 'source/' + side + '/' + suffix
    for path in archive.iterdir():
        if path.is_file() and path.name != 'sources-after.json':
            selected[path] = 'archive/' + path.name
    for label in ('health-before', 'health-after', 'units-before', 'units-after',
                  'help', 'ninfer-fastest-pg19-512-rep1',
                  'ours-story-128-auto-off-2-bf16-instrumented'):
        for path in (archive / 'cli').glob(label + '.*'):
            selected[path] = 'archive/cli/' + path.name
    originals = {path for path in live.rglob('*') if path.is_file()}
    originals.update(path for path in archive.rglob('*') if path.is_file())
    originals.update(path for path in build.iterdir() if path.is_file())
    source_maps = json.loads((archive / 'sources-before.json').read_text())
    input_paths = {Path(name) for values in source_maps.values() for name in values}
    originals.update(input_paths)
    for binding in ('original-bindings.json', 'installed-bindings.json'):
        originals.update(Path(name) for name in json.loads((live / binding).read_text()))
    known: dict[str, str] = {}
    for values in source_maps.values():
        known.update(values)
    for binding in ('original-bindings.json', 'installed-bindings.json'):
        known.update(json.loads((live / binding).read_text()))
    records = []
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as bundle:
        for path in sorted(originals):
            size = path.stat().st_size
            digest = known.get(str(path))
            if digest is None or path in selected:
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            stored = selected.get(path)
            if stored is not None:
                data = path.read_bytes()
                if len(data) > 20000:
                    stored += '.gz'
                    data = gzip.compress(data, mtime=0)
                info = tarfile.TarInfo(stored)
                info.size = len(data)
                bundle.addfile(info, io.BytesIO(data))
            records.append({'original': str(path), 'sha256': digest, 'bytes': size,
                            'stored': stored, 'reason': 'verbatim receipt, optionally gzip' if stored
                            else 'hash/size only; redundant dump, source tree, binary, model, or archive input',
                            'hash_basis': 'recorded binding' if str(path) in known and path not in selected
                            else 'direct read during collection'})
        data = gzip.compress(json.dumps(records, separators=(',', ':')).encode(), mtime=0)
        info = tarfile.TarInfo('originals.json.gz')
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))
        counts = {'live_seal_entries': 1241, 'archive_sealed_files': 932,
                  'archive_directory_files': sum(p.is_file() for p in archive.rglob('*')),
                  'archive_primary_input_files': len(set(source_maps[next(iter(source_maps))]) |
                      set(source_maps[list(source_maps)[1]])),
                  'original_records': len(records), 'selected_receipts': len(selected)}
        data = json.dumps(counts, indent=2).encode() + b'\n'
        info = tarfile.TarInfo('counts.json')
        info.size = len(data)
        bundle.addfile(info, io.BytesIO(data))


if __name__ == '__main__':
    main()
