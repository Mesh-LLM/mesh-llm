#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B package.py, once before sealing. No dependencies required.
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parent
Q: Final = Path('/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/opencode/selected-cpu-qualification-20261017.UdJqjc')
REPO: Final = ROOT.parents[4]


def main() -> None:
    """Copy exact evidence and bind all excluded qualification artifacts."""
    (ROOT / 'originals').mkdir()
    inventory = []
    excluded = []
    for path in sorted(Q.rglob('*')):
        entry = {'path': str(path), 'relative': str(path.relative_to(Q)),
                 'mode': oct(path.lstat().st_mode & 0o777)}
        assert not path.is_symlink(), path
        if path.is_dir():
            entry['type'] = 'directory'
        else:
            assert path.is_file(), path
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            entry.update(type='file', bytes=path.stat().st_size, sha256=digest)
            if path.parent == Q:
                if path.name == 'depth1-off.json' or path.name.startswith(('observed-', 'expected-')) and path.suffix == '.bin':
                    excluded.append({**entry, 'reason': 'Raw report and complete arithmetic arrays exceed the 2000000-byte package budget; retained externally, not reexecuted by local verifier.'})
                else:
                    shutil.copyfile(path, ROOT / 'originals' / path.name)
        inventory.append(entry)
    with gzip.GzipFile(filename=str(ROOT / 'qualification-inventory.json.gz'), mode='wb', mtime=0) as stream:
        stream.write(json.dumps(inventory, sort_keys=True).encode())
    (ROOT / 'excluded.json').write_text(json.dumps(excluded, indent=2) + '\n')
    for line in (Q / 'source-before.sha256').read_text().splitlines():
        digest, relative = line.split('  ', 1)
        source = REPO / relative
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest, relative
        destination = ROOT / 'sources' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    report = (Q / 'depth1-off.json').read_text()
    document = json.loads(report)
    control = document['layer00_diagnostic']['report']['recurrence_operands']['report']['same_operand_control']
    for item in json.loads((Q / 'observed-manifest.json').read_text()):
        node = control
        components = item['path'].split('/')
        for component in components[:-1]:
            node = node[int(component)] if isinstance(node, list) else node[component]
        key = components[-1]
        raw = node[key]
        assert raw['bytes'] == item['bytes'] and raw['sha256'] == item['sha256']
        assert hashlib.sha256(bytes.fromhex(raw['little_endian_hex'])).hexdigest() == item['sha256']
        node[key] = {'bytes': raw['bytes'], 'sha256': raw['sha256'],
                     'excluded_little_endian_hex': str(Q / item['file'])}
    with gzip.GzipFile(filename=str(ROOT / 'report-metadata.json.gz'), mode='wb', mtime=0) as stream:
        stream.write((json.dumps(document, indent=2) + '\n').encode())
    review = {
        'status': 'PENDING', 'reviewer': 'bg_5bd12858',
        'reviewed_reference': 'crates/mesh-specialize/reference/gdn_selected_recurrent.rs',
        'reviewed_reference_sha256': '5d7e1a37577c86350ee623ff6c6f3c1691e040c40af4685a7a2ec6c031336ddf',
        'actual_source_references': (Q / 'source-before.sha256').read_text().splitlines(),
        'parent_reported_independent_checks': 'Parent reports recomputation of all 26 raw arrays, 10 expected hashes, 20 exact byte comparisons, 3 independent history windows, 22 retained hashes and 14 source hashes. This packager does not claim to have performed the parent checks or received completed general review.',
    }
    (ROOT / 'review.json').write_text(json.dumps(review, indent=2) + '\n')
    print('Payload constructed; generate manifest only after checks and metadata are final.')


if __name__ == '__main__':
    main()
