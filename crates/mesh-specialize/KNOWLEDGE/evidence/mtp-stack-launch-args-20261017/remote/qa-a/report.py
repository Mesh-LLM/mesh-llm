# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2,<3"]
# ///
# How to run: python3 report.py ROOT
import json
import random
import subprocess
import sys
from pathlib import Path

from checker import plans

out = Path(sys.argv[1])
sys.path.insert(0, str(out / 'tools'))
import stats

samples = []
diagnostics = []
for plan in plans(out):
    if plan.phase != 'timing':
        continue
    for side in ('baseline', 'candidate'):
        source = out / 'raw' / f'{plan.tag}-{side}.json'
        raw = json.loads(source.read_text())
        metrics, info, reasons = stats.ours_metrics(raw, 'model')
        assert not reasons
        info['side_mapping'] = 'ninfer=baseline OUR runtime; ours=candidate OUR runtime'
        samples.append({'schema': 'matched-sample-v1', 'side': 'ninfer' if side == 'baseline' else 'ours',
                        'cell': f'{plan.spec}-bf16,in={raw["prompt_tokens"]}', 'kv': 'bf16', 'mode': plan.spec,
                        'input_tokens': raw['prompt_tokens'], 'rep': plan.rep, 'order': plan.order,
                        'status': 'ok', 'valid': True, 'reasons': [], 'metrics': {name: metrics.get(name) for name in stats.METRICS},
                        'info': info, 'source': str(source)})
        rep = raw['repetitions'][0]
        phases = rep['speculation']['phase_seconds']
        diagnostics.append({'cell': f'{plan.spec}-bf16,in={raw["prompt_tokens"]}', 'rep': plan.rep, 'side': side,
                            'metrics': {'committed_output_wall_seconds': rep['committed_output_timing']['wall_seconds'],
                                        'committed_output_tok_s': rep['committed_output_timing']['tokens_per_second'],
                                        'pure_decode_seconds': rep['decode_total_seconds'],
                                        'sequence_wall_seconds': rep['sequence_wall_seconds'],
                                        'draft_teacher_verify_seconds': sum(phases[key] for key in ('draft', 'teacher', 'verify')),
                                        'draft_teacher_seconds': phases['draft'] + phases['teacher']}})
(out / 'samples.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in samples))
report = stats.analyze(samples, (out / 'expected-cells.txt').read_text().split(), {'target_prefill_ms', 'ttft_ms', 'decode_tok_s', 'full_request_ms'})
(out / 'stats.json').write_text(json.dumps(report, indent=2))
(out / 'stats.md').write_text((out / 'boundaries.txt').read_text() + '\n' + stats.markdown(report))
gate = subprocess.run(['python3', str(out / 'tools/report_gate.py'), '--report', str(out / 'stats.json'),
                       '--samples', str(out / 'samples.jsonl'), '--expect-cells', str(out / 'expected-cells.txt'), '--out', str(out / 'gate.json')])
(out / 'gate.exit').write_text(str(gate.returncode) + '\n')
results = []
for cell in sorted({row['cell'] for row in diagnostics}):
    lookup = {(row['rep'], row['side']): row for row in diagnostics if row['cell'] == cell}
    for metric in next(iter(lookup.values()))['metrics']:
        ratios = [lookup[rep, 'candidate']['metrics'][metric] / lookup[rep, 'baseline']['metrics'][metric] for rep in range(1, 8)]
        boot = stats.bootstrap_ci(ratios, random.Random(stats.BOOTSTRAP_SEED))
        student = stats.t_ci(ratios)
        lower, upper = min(boot[0], student[0]), max(boot[1], student[1])
        direction = 'higher' if metric.endswith('tok_s') else 'lower'
        results.append({'cell': cell, 'metric': metric, 'n': 7, 'candidate_over_baseline_ratios': ratios,
                        'median_ratio': stats.statistics.median(ratios), 'bootstrap_95': boot, 't_log_95': student,
                        'envelope_95': [lower, upper], 'verdict': stats.verdict(direction, stats.statistics.median(ratios), lower, upper),
                        'improvement_supported': lower > 1 if direction == 'higher' else upper < 1,
                        'diagnostic_only': True})
(out / 'diagnostic-raw.json').write_text(json.dumps(diagnostics, indent=2))
(out / 'diagnostic-ci.json').write_text(json.dumps(results, indent=2))
print(json.dumps({'gate': json.loads((out / 'gate.json').read_text()), 'diagnostics': results}, indent=2))
