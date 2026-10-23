"""Usage: kernel_vs_acceptance.py RUN_DIR"""
import json
import statistics
import sys
from pathlib import Path


def rep(path):
    try:
        r = json.loads(path.read_text())['repetitions'][0]
    except (json.JSONDecodeError, KeyError, IndexError):
        return None
    s = r.get('speculation') or {}
    rounds = s.get('rounds') or 0
    return {
        'rounds': rounds, 'accepted': s.get('accepted'),
        'verify_ms_round': (s.get('phase_seconds', {}).get('verify', 0) / rounds * 1000) if rounds else None,
        'prefill_ms': r['prefill_seconds'] * 1000, 'draft_ms': (r.get('draft_prefill_seconds') or 0) * 1000,
        'full_s': r['native_request_wall_seconds'],
    }


def med(rows, key):
    vals = [x[key] for x in rows if x[key] is not None]
    return statistics.median(vals) if vals else None


print('| Cell | Arm | Rounds | Accepted | Verify ms/round | Prefill ms | Draft prefill ms | Full request s |')
print('|---|---|---|---|---|---|---|---|')
for cell in sorted(Path(sys.argv[1]).glob('iso-*')):
    arms = sorted({p.name.rsplit('-r', 1)[0] for p in cell.glob('*-r*.json')}, key=lambda a: (a != 'off', a))
    for arm in arms:
        rows = [x for x in (rep(p) for p in sorted(cell.glob(f'{arm}-r*.json'))) if x is not None]
        if not rows:
            continue
        rounds = sorted({int(x['rounds'] or 0) for x in rows})
        accepted = sorted({int(x['accepted'] or 0) for x in rows})
        vr = med(rows, 'verify_ms_round')
        print(f"| {cell.name[4:]} | {arm} | {rounds} | {accepted} | {vr:.3f} | {med(rows, 'prefill_ms'):.1f} | "
              f"{med(rows, 'draft_ms'):.2f} | {med(rows, 'full_s'):.4f} |" if vr is not None else
              f"| {cell.name[4:]} | {arm} | - | - | - | {med(rows, 'prefill_ms'):.1f} | - | {med(rows, 'full_s'):.4f} |")
