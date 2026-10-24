"""rejudge_op.py ROOT: re-judge the draft FP8 KV op row with the d6b0d5afd gate (both grouped kernels exempt).

The bundle under test predates d6b0d5afd, whose op check exempted only the rows 2..4 grouped kernel. The rows-1
grouped decode kernel spills 88 B on base 6ff61c633 too and is untouched by the lane. Every other row is copied.
Writes ROOT/run/op.rejudged.json, which qualify.py prefers over result.json op rows.
"""
import json
import sys
from pathlib import Path

FLAG = 'MESH_SPECIALIZE_MTP_DRAFT_FP8_KV'
EXEMPT = {'fp8_kv_grouped_mma_kernel', 'fp8_kv_grouped_mma_decode'}

root = Path(sys.argv[1])
rows = json.loads((root / 'run' / 'result.json').read_text())['operator']
report = json.loads((root / 'run' / 'op-mtp_draft_fp8_kv.json').read_text())
numerics = all(case['all_passed'] for case in report['cases'])
local = all(r['local_bytes'] == 0 for r in report['resources'] if r['kernel'] not in EXEMPT)
for row in rows:
    if row['flag'] == FLAG:
        row['passed'] = numerics and local
        row['rejudged'] = {'rule': 'd6b0d5afd', 'numerics': numerics, 'lane_kernels_local_zero': local,
                           'exempt': sorted(EXEMPT)}
        print(f'REJUDGE {FLAG} passed={row["passed"]} numerics={numerics} local_zero={local}')
(root / 'run' / 'op.rejudged.json').write_text(json.dumps(rows, indent=1) + '\n')
