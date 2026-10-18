# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3.13 -B verify.py [package-directory]
"""Verify retained evidence, not excluded arithmetic or executable behavior."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tomllib
from typing import Final

LIMIT: Final = 1_500_000


class EvidenceError(Exception):
    """A retained record violates the evidence contract."""


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise EvidenceError(detail)


def raw(root: Path, name: str) -> bytes:
    path = root / name
    require(path.is_relative_to(root) and not path.is_symlink(), name)
    require(path.stat().st_size <= LIMIT, name)
    data = path.read_bytes()
    if name.endswith('.gz'):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            data = stream.read(5_000_001)
        require(len(data) <= 5_000_000, 'decompression bound')
    return data


def load(root: Path, name: str):
    return json.loads(raw(root, name))


def exits(root: Path, name: str) -> dict[str, str]:
    return dict(line.split('=', 1) for line in raw(root, name).decode().splitlines())


def verify_files(root: Path) -> None:
    seal = load(root, 'seal.json')
    files = [p for p in root.rglob('*') if p.is_file() or p.is_symlink()]
    require(len(files) <= 400, 'membership bound')
    require(all(not path.is_symlink() for path in files), 'symlink member')
    require(sum(p.stat().st_size for p in files) <= LIMIT, 'package size')
    require({str(p.relative_to(root)) for p in files} == set(seal) | {'seal.json'}, 'membership')
    for name, record in seal.items():
        path = root / name
        require(not path.is_symlink() and '..' not in Path(name).parts, 'unsafe member')
        data = path.read_bytes()
        require(len(data) == record['bytes'], 'size: '+name)
        require(hashlib.sha256(data).hexdigest() == record['sha256'], 'hash: '+name)
    inventory = load(root, 'inventory.json')
    require(inventory == load(root, 'collection-before.json.gz'), 'before inventory')
    require(inventory == load(root, 'collection-after.json.gz'), 'originals changed')
    require(len({row['path'] for row in inventory}) == len(inventory), 'duplicate original')
    for row in inventory:
        require(len(row['sha256']) == 64 and row['bytes'] >= 0 and bool(row['reason']), 'inventory record')
        if row['retained'] is not None:
            data = raw(root, row['retained'])
            require(len(data) == row['bytes'], 'original size')
            require(hashlib.sha256(data).hexdigest() == row['sha256'], 'original hash')


def verify_results(root: Path) -> None:
    result = load(root, 'success/runner/result.json')
    require(result == load(root, 'mac/result.json'), 'original result correspondence')
    expected = load(root, 'success/runner/expected-manifest.json')
    observed = load(root, 'success/runner/observed-manifest.json')
    require(expected == load(root, 'mac/expected-manifest.json'), 'expected correspondence')
    require(len(expected) == 10 and len(observed) == 26, 'array cardinality')
    require(result['shape'] == dict(rows=2, key_heads=16, value_heads=48, width=128), 'fixture scope')
    comparisons = result['comparisons']
    require(len(comparisons) == 20 and result['executed_components'] == 20, 'comparison count')
    require(result['passed_components'] == 20 and result['unexecuted'] == [], 'completion')
    require(result['raw_arrays_admitted'] == 26 and result['reference_run_calls'] == 1, 'admission')
    require(sum(c['bytes'] for c in comparisons) == 25657344, 'comparison bytes')
    require(sum(c['words'] for c in comparisons) == 6481920, 'comparison words')
    require([c['name'] for c in comparisons] == result['comparison_plan'], 'plan')
    by_path = {row['path']: row for row in observed}
    by_name = {row['name']: row for row in expected}
    inventory = load(root, 'inventory.json')
    external = {row['relative']: row for row in inventory if row['root'] == 'success'}
    for row in expected + observed:
        bound = external['runner/'+row['file']]
        require(bound['sha256'] == row['sha256'] and bound['bytes'] == row['bytes'], 'array binding')
    for comparison in comparisons:
        name, path = comparison['name'].split(' vs ')
        require(comparison['status'] == 'PASS', 'comparison status')
        require(comparison['observed_sha256'] == by_path[path]['sha256'], 'observed binding')
        require(comparison['expected_sha256'] == comparison['observed_sha256'], 'exact comparison')
        if not path.startswith('raw_results/O1/output_'):
            require(comparison['expected_sha256'] == by_name[name]['sha256'], 'expected binding')
    fixture = external['runner/depth1-off.json']
    require(result['input_sha256'] == fixture['sha256'] and fixture['bytes'] == 54350651, 'fixture binding')
    negatives = load(root, 'success/runner/negative-checks.json')
    require(negatives[0]['accepted'] is True, 'valid raw admission')
    require(all(row['rejected'] for row in negatives[1:5]), 'negative admission')
    require(negatives[5]['status'] == 'FAIL' and negatives[5]['first_mismatch']['word_offset'] == 7, 'flipped bit')


def verify_execution(root: Path) -> None:
    success = exits(root, 'success/exit-codes.txt')
    require(success == {name+'_exit': '0' for name in ('reference-tests','driver-build','negative','qualification','process')}, 'retry exits')
    failed = exits(root, 'failed/exit-codes.txt')
    require(failed == {'prepare_exit':'0','reference-tests_exit':'0','driver-build_exit':'101','process_exit':'101'}, 'failed exits')
    blocked = load(root, 'failed/outcome.json')
    require(blocked['comparison_status'] == blocked['negative_checks'] == 'NOTRUN', 'failed NOTRUN')
    require(blocked['executed_comparisons'] == 0, 'failed comparison count')
    for label in ('success', 'failed'):
        log = raw(root, label+'/reference-tests.log').decode()
        names = re.findall(r'^test (\S+) \.\.\. ok$', log, re.MULTILINE)
        require(len(names) == len(set(names)) == 21, 'actual test records')
        require(re.search(r'test result: ok\. 21 passed; 0 failed;', log) is not None, 'test summary')
        for name in ('fixture','services','health'):
            suffix = '.sha256' if name == 'fixture' else ('.json' if name == 'health' else '.txt')
            require(raw(root,label+'/'+name+'-before'+suffix) == raw(root,label+'/'+name+'-after'+suffix), 'preservation '+name)
            require(raw(root,label+'/'+name+'.diff') == b'', 'preservation diff')
    require(raw(root,'success/failed-run.diff') == b'', 'failed root preservation')
    summary = load(root,'preservation-summary.json')
    require(summary['success/failed-run-before.sha256'] == summary['success/failed-run-after.sha256'], 'full failed manifests')
    require(summary['success/source-before.sha256']['sha256'] == summary['failed/exported-source-before.sha256']['sha256'], 'full source manifests')
    for label in ('success','failed'):
        require(summary[label+'/selected-source-binding']['all_match'] is True, 'selected sources against full manifest')
    inventory = load(root,'inventory.json')
    for row in inventory:
        key = row['root']+'/'+row['relative']
        if key in summary:
            require(row['sha256'] == summary[key]['sha256'] and row['bytes'] == summary[key]['bytes'], 'preservation manifest binding')
    for name, count in (('success/source-integrity.txt.gz',24782),('success/failed-run-integrity.txt.gz',25695)):
        lines = raw(root,name).decode().splitlines()
        require(len(lines) == count and all(line.endswith(': OK') for line in lines), 'full preservation checks')
    sandbox = exits(root, 'success/sandbox.txt')
    require(sandbox['MemoryMax'] == '42949672960' and sandbox['PrivateDevices'] == 'yes' and sandbox['DevicePolicy'] == 'closed', 'sandbox')
    env = exits(root, 'success/execution.env')
    require(env['CUDA_VISIBLE_DEVICES'] == '' and env['NVIDIA_VISIBLE_DEVICES'] == 'void' and env['CARGO_NET_OFFLINE'] == 'true', 'CPU offline environment')
    require(all(name not in env for name in ('RUSTFLAGS','CARGO_ENCODED_RUSTFLAGS','LD_PRELOAD','LD_LIBRARY_PATH')), 'floating-point environment')


def verify_dependencies(root: Path) -> None:
    lock = raw(root, 'success/Cargo.lock')
    require(lock == raw(root,'success/runner/Cargo.lock') == raw(root,'mac/Cargo.lock') == raw(root,'failed/runner/Cargo.lock'), 'unchanged lock')
    packages = tomllib.loads(lock.decode())['package']
    require(len(packages) == 55, 'all lock packages')
    registry = [p for p in packages if 'checksum' in p]
    require(len(registry) == 52, 'registry cardinality')
    rows = load(root,'inventory.json')
    archives = {Path(row['path']).name: row for row in rows if '/cargo-home/registry/cache/' in row['path']}
    require(len(archives) == 52, 'actual archive inventory')
    for package in registry:
        archive = archives[package['name']+'-'+package['version']+'.crate']
        require(archive['sha256'] == package['checksum'], 'locked checksum')
    source = raw(root,'success/Cargo.toml').decode().splitlines()
    runner = raw(root,'success/runner/Cargo.toml').decode().splitlines()
    changed = [(left,right) for left,right in zip(source,runner,strict=True) if left != right]
    require(len(changed) == 1 and all('mesh-specialize = { path = ' in line for line in changed[0]), 'only path dependency changed')
    for label in ('success','failed'):
        require(raw(root,label+'/runner/main.rs.gz') == raw(root,'mac/main.rs.gz'), 'driver source')
        require(raw(root,label+'/runner/admission.rs') == raw(root,'mac/admission.rs'), 'admission source')
        require(raw(root,label+'/runner/comparison.rs') == raw(root,'mac/comparison.rs'), 'comparison source')
    binding = raw(root,'failed/export-binding.txt').decode()
    require('44812b6570920be5d019f7457e421686bc470c81' in binding, 'source ref')
    reference = 'src/crates/mesh-specialize/reference/gdn_selected_recurrent.rs'
    require(raw(root,'success/'+reference) == raw(root,'failed/'+reference), 'reference source identity')
    require(hashlib.sha256(raw(root,'success/'+reference)).hexdigest() == '5d7e1a37577c86350ee623ff6c6f3c1691e040c40af4685a7a2ec6c031336ddf', 'reference identity')


def verify(root: Path) -> None:
    verify_files(root)
    verify_results(root)
    verify_execution(root)
    verify_dependencies(root)
    print('PASS: package integrity, bindings, 20 recorded comparisons, 21 test records, failed exits, preservation, CPU sandbox')
    print('Excluded arithmetic is NOT recomputed. Independent Linux qualification review completed by general reviewer bg_d0857d12.')
    print('Review scope: one Linux x86_64 host, one immutable layer00 two-row fixture only; no native admission or performance qualification.')


if __name__ == '__main__':
    verify(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent)
