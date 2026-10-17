# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B audit_native.py EVIDENCE_ROOT
import hashlib
import json
import pathlib
import sys
from decimal import Decimal

root = pathlib.Path(sys.argv[1])
results = json.loads((root / 'results.json').read_text())
arithmetic = []
for record in results:
    if not record['label'].startswith('ninfer-'):
        continue
    argv = record['argv']
    expected = json.loads(pathlib.Path(argv[argv.index('--expect') + 1]).read_text())
    log = pathlib.Path(argv[argv.index('--request-log') + 1])
    events = [json.loads(line, parse_float=Decimal) for line in log.read_text().splitlines()]
    done, = [event for event in events if event['event'] == 'request_done' and
             event['server_instance_id'] == expected['server_instance_id'] and
             event['request']['request_id'] == expected['request_id']]
    total = done['timings_seconds']['total']
    prepare = done['timings_seconds']['prepare']
    output = json.loads(record['stdout'])
    assert output['native_request_wall_seconds'] == float(total) - float(prepare)
    arithmetic.append(dict(label=record['label'], total_lexeme=str(total), prepare_lexeme=str(prepare),
                           exact_decimal_subtraction=str(total - prepare),
                           exact_binary64_subtraction_hex=(float(total) - float(prepare)).hex(),
                           output_seconds=output['native_request_wall_seconds']))
assert len(arithmetic) == 245
(root / 'exact-arithmetic.json').write_text(json.dumps(arithmetic, indent=2) + '\n')
manifest = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob('*')) if path.is_file() and path.name != 'evidence-sha256.json'}
(root / 'evidence-sha256.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
print(json.dumps(dict(exact_arithmetic_rows=len(arithmetic), evidence_files=len(manifest))))
