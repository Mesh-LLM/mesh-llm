#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B verify.py [PACKAGE]. Read-only, no archived execution.
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from typing import Final, TypeAlias

Json: TypeAlias = None | bool | int | float | str | list['Json'] | dict[str, 'Json']
REPORT: Final = 'fb6896c55429a84c1a0dd5f23e0b789ff89ab40bc5431c54cf7ec50298f9d1ed'
ORDER: Final = '20430d21525d32362687f29f34a2259762ac02e503845036041dccf2dbb91fdf'
COMPARISONS: Final = 'ba8c707196614a001a26a0cb9d128db4d36395a43644ddd0453b971ee8820eda'
FIELDS: Final = list(zip(['S0','H0','Q','K','full_conv','beta','decay','prepared_history','readout_bf16','readout_fp32','projected_qkv'],[3145728,61440,40960,40960,102400,480,960,61440,61440,122880,102400]))


class InvalidEvidence(Exception):
    pass


def require(condition: bool, context: str) -> None:
    if not condition:
        raise InvalidEvidence(context)


def pairs(items: list[tuple[str, Json]]) -> dict[str, Json]:
    result = dict(items)
    require(len(result) == len(items), 'duplicate JSON key')
    return result


def constant(value: str) -> None:
    raise InvalidEvidence('nonfinite JSON: ' + value)


def raw_file(path: Path) -> bytes:
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix == '.gz' else raw


def load(path: Path) -> Json:
    return json.loads(raw_file(path), object_pairs_hook=pairs, parse_constant=constant)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def safe(name: str) -> bool:
    path = PurePosixPath(name)
    return bool(name) and not path.is_absolute() and all(part not in ('','.','..') for part in name.split('/')) and '\\' not in name and '\x00' not in name


def digest(value: str) -> bool:
    return re.fullmatch('[0-9a-f]{64}', value) is not None


def canonical(value: Json) -> str:
    return sha(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def check_gate(root: Path) -> None:
    gate = load(root/'derived/gate.json.gz')
    require(gate['status']=='PASS', 'observed gate status')
    require(gate['state_history_comparisons']=={'required':480,'attempted':480,'pass':480,'fail':0,'NOTRUN':0}, 'observed counters')
    for key in ['independently_replayable_all_layers','model_quality_qualified','native_mtp_admitted','passing_arrays_retained','performance_claim','safety_qualified']:
        require(gate[key] is False, 'limitation: '+key)
    for key in ['cause','first_failure','retention_error']:
        require(gate[key] is None, 'observed '+key)
    captures=gate['captured_layers']
    require(len(captures)==48, 'capture count')
    for ordinal,capture in enumerate(captures):
        require(set(capture)=={'ordinal','physical_layer','fields'}, 'capture schema')
        require(capture['ordinal']==ordinal and capture['physical_layer']==ordinal+ordinal//3, '48-layer bijection')
        require([(field['name'],field['bytes']) for field in capture['fields']]==FIELDS, 'width5 eleven-field mapping')
        for field in capture['fields']:
            require(set(field)=={'name','bytes','sha256'} and digest(field['sha256']), 'field descriptor')
    comparisons=gate['comparisons']
    require(len(comparisons)==3296, 'comparison count')
    names=[item['name'] for item in comparisons]
    require(sha(json.dumps(names,separators=(',',':')).encode())==ORDER, 'exact comparison order')
    required=[item for item in comparisons if re.fullmatch(r'prefix\d+/layer\d+/(state|history)',item['name'])]
    expected=[f'prefix{prefix}/layer{ordinal+ordinal//3}/{component}' for prefix in range(1,6) for ordinal in range(48) for component in ['state','history']]
    require([item['name'] for item in required]==expected, '480 ordered prefix1..5 requirements')
    for item in required:
        require(item['bytes']==(3145728 if item['name'].endswith('/state') else 61440), 'required extent')
    for item in comparisons:
        require(set(item)=={'name','expected','actual','passed','bytes','first_byte'}, 'comparison schema')
        require(item['passed'] is True and item['expected']==item['actual'] and digest(item['actual']), 'comparison hash agreement')
        require(type(item['bytes']) is int and item['bytes']>0 and item['first_byte'] is None, 'comparison extent')
    require(canonical(comparisons)==COMPARISONS, 'all original comparison hashes/flags/extents')
    require(gate['resources']['physical_rows']==5 and gate['resources']['measured_peak'] is False, 'resource scope')
    require(sha(raw_file(root/'derived/gate.json.gz'))=='fbfa0b6ffaab6e896e9b4bddf2113e76e5c20a5588f848d5252c705f420dc345', 'lossless derived gate')


def check_receipts(root: Path) -> None:
    legacy=load(root/'derived/legacy-and-inputs.json.gz')
    for key in ['all_passed','native_mtp_admitted','timing_claim','source_arithmetic_qualified']:
        require(legacy[key] is False, 'legacy limit: '+key)
    require([case['passed'] for case in legacy['cases']]==[False]*5, 'legacy cases remain failed')
    require([case['fold']['passed'] for case in legacy['cases']]==[False]*4+[True], 'legacy fold outcome')
    require(len(legacy['cases'][0]['fold']['mismatched_regions'])==127, 'legacy 127/128 failure')
    require(legacy['cases'][0]['verify_input']==[760,9663,9663,9663,9663], 'actual production accepted0 input')
    require(legacy['depth']==4 and legacy['verify_rows']==5 and legacy['kv_dtype']=='bf16', 'N5 geometry')
    require(legacy['prompt_token_ids']==load(root/'run/prompt.json') and len(legacy['prompt_token_ids'])==106, 'frozen story106')
    require({key:legacy[key] for key in ['all_passed','cases','native_mtp_admitted']}==load(root/'run/legacy-snapshot.json.gz'), 'original N5 legacy snapshot')
    for name,rc in [('workload-exit',1),('strict-check-exit',1),('observation-check-exit',0),('orchestration-exit',0)]:
        require(load(root/('run/'+name+'.json'))['rc']==rc, 'distinct exit: '+name)
    require(load(root/'run/strict-check.json.gz')['passed'] is False, 'legacy checker failure')
    observation=load(root/'run/independent-observation.json')
    require(observation['status']=='PASS' and observation['checker_errors']==[] and observation['retained_arrays']==[], 'observation receipt')
    require(observation['report_sha256']==REPORT and observation['comparisons']==3296 and observation['field_descriptors']==528, 'observation binding')
    require(load(root/'run/preservation-check.json')=={'passed':True,'files':26120}, 'historical preservation')
    audit=load(root/'run/final-audit.json')
    require(audit['workload_invocations']==1 and audit['owned_groups_empty'] is True and audit['services_exact'] is True and audit['health200'] is True, 'lifecycle receipt')
    invocation=load(root/'run/depth4-off.invocation.json')
    require(invocation['argv'][invocation['argv'].index('--depth')+1]=='4' and invocation['derived_capacity']==111, 'actual argv depth/capacity')
    require(invocation['env']['MESH_SPECIALIZE_VERIFY_GRAPH']=='off' and invocation['env']['MESH_SPECIALIZE_DECODE_GRAPH']=='off', 'eager-only')
    artifacts=load(root/'run/artifact-bindings.json')
    require(list(artifacts.values())==['7ca3910c4c8c728d8231043d2ff57dcd200143a5cd227f153e4d796f3a581191','0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e','74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'], 'binary/PTX/model bindings')
    for name in ['all-target-check','warning-denying-check','strict-clippy','library-clippy']:
        for prefix in ['', 'baseline-']:
            require((root/('build/'+prefix+name+'.exit')).read_text().strip()=='101', 'failed build: '+prefix+name)
    require((root/'build/no-console-print.exit').read_text().strip()=='1', 'archived console failure')
    fresh=load(root/'fresh-health-services.json')
    require(fresh['read_only'] is True and fresh['health']['rc']==0 and fresh['health']['stdout'].endswith('\n200'), 'fresh health')
    require('ActiveState=active\n' in fresh['services']['ninfer-qwen38.service']['stdout'] and 'ActiveState=inactive\n' in fresh['services']['battlecity-comfy.service']['stdout'], 'fresh services')


def verify(root: Path) -> None:
    require(not root.is_symlink(), 'package symlink')
    manifest=load(root/'manifest.json')
    require(set(manifest)=={'schema','files'} and manifest['schema']==1, 'manifest schema')
    declared=manifest['files']
    actual=set()
    total=0
    for path in root.rglob('*'):
        require(not path.is_symlink(), 'symlink: '+str(path))
        require(path.is_dir() or stat.S_ISREG(path.stat().st_mode), 'special file')
        if path.is_file():
            actual.add(path.relative_to(root).as_posix())
            total+=path.stat().st_size
    require(total<=2000000, 'logical package budget')
    require(actual==set(declared)|{'manifest.json'}, 'exact membership')
    for name,binding in declared.items():
        require(safe(name) and set(binding)=={'bytes','sha256'}, 'unsafe path/binding')
        raw=(root/name).read_bytes()
        require(type(binding['bytes']) is int and len(raw)==binding['bytes'] and sha(raw)==binding['sha256'], 'size/hash: '+name)
        if name.endswith(('.json','.json.gz')):
            load(root/name)
    inventory=load(root/'inventory.json')
    require(inventory['review']=='APPROVED' and inventory['derived']['sha256']==REPORT and inventory['derived']['bytes']==111057856, 'report/review binding')
    originals=set()
    for entry in inventory['entries']:
        require(entry['original'].startswith('/') and entry['original'] not in originals and digest(entry['sha256']) and type(entry['bytes']) is int and entry['bytes']>=0, 'original inventory')
        originals.add(entry['original'])
        require(bool(entry['reason']), 'omission/retention reason')
        if entry['retained']:
            require(safe(entry['copy']) and entry['copy'] in declared, 'copy membership')
            raw=raw_file(root/entry['copy'])
            require(len(raw)==entry['bytes'] and sha(raw)==entry['sha256'], 'original copy identity')
    before=load(root/'bindings-before.json')
    require(before==load(root/'bindings-after.json'), 'originals changed')
    require(before=={entry['original']:{'bytes':entry['bytes'],'sha256':entry['sha256']} for entry in inventory['entries'] if entry['verification']=='observed rehash'}, 'observed originals inventory')
    require({entry['path'] for entry in inventory['top_level_boundary'] if entry['kind']=='regular'}<=originals, 'complete top-level regular-file boundary')
    check_gate(root)
    check_receipts(root)


def main() -> int:
    try:
        verify(Path(sys.argv[1]) if len(sys.argv)==2 else Path(__file__).resolve().parent)
    except (InvalidEvidence,OSError,ValueError,KeyError,TypeError,EOFError) as error:
        print('FAIL',type(error).__name__,str(error))
        return 1
    print('PASS retained integrity: 480/480 required, 3296 comparisons, 48 captures, 528 descriptors; legacy FAIL; independent arithmetic NOTRUN; recorded independent review APPROVED for bounded diagnostic ONLY, not granted by this verifier.')
    return 0


if __name__=='__main__':
    sys.exit(main())
