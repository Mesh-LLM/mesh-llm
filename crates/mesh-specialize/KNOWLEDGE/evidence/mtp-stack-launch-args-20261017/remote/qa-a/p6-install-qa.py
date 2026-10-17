# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 p6-install-qa.py ROOT
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = root / 'qa-a'
old = Path('/home/ndizazzo/dev/mesh/worktrees/commit-wall-20261017.q1iXz3')
matched = old / 'fixtures/matched-prompts.json'
assert hashlib.sha256(matched.read_bytes()).hexdigest() == '169f711cb76e60d8365306fa085edd3a678265fed9a46b4d75e2e79d77499d23'
shutil.copy2(matched, out / 'fixtures/matched-prompts.json')
manifest = []
for prompt in json.loads(matched.read_text())['prompts']:
    if prompt['name'] not in ('story-128', 'pg19-512', 'wiki-2k', 'pg19-8k'):
        continue
    tokens = prompt['tokens']
    assert len(tokens) == prompt['token_count']
    (out / 'fixtures' / f"{prompt['name']}.txt").write_text(','.join(map(str, tokens)))
    manifest.append({'fixture': prompt['name'], 'ids': len(tokens)})
for name, count, digest in [('tokens-eos-pending', 26, 'fb44dd4aa97c80000d57d72fa57afaffdb46ffcd2535c51c7558f52240baebb1'),
                             ('tokens-eos-short', 25, '82914f80d53fc262e5e9ac0ccc45a5c86165d39d893d26af17eda8732de6e1a9')]:
    source = old / 'qa-a/fixtures' / f'{name}.txt'
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert len(source.read_text().strip().split(',')) == count
    shutil.copy2(source, out / 'fixtures' / source.name)
    manifest.append({'fixture': name, 'ids': count})
(out / 'fixture-counts.json').write_text(json.dumps(manifest, indent=2))
rows = []
for spec in ('mtp1', 'mtp4'):
    for kv in ('bf16', 'fp8'):
        for graph in ('auto', 'off'):
            for count in (2, 6):
                rows.append(('story-128', graph, spec, count, kv, 'host-seed-device-suffix', 'identity', 0, 'AB'))
for mode in ('device-seed', 'host'):
    for graph in ('auto', 'off'):
        rows.append(('story-128', graph, 'mtp4', 6, 'bf16', mode, 'identity', 0, 'AB'))
for graph in ('auto', 'off'):
    rows.append(('pg19-8k', graph, 'mtp4', 256, 'bf16', 'host-seed-device-suffix', 'identity', 0, 'AB'))
for fixture in ('tokens-eos-pending', 'tokens-eos-short'):
    for spec in ('mtp1', 'mtp4'):
        for graph in ('auto', 'off'):
            rows.append((fixture, graph, spec, 16, 'bf16', 'host-seed-device-suffix', 'identity', 0, 'AB'))
assert len(rows) == 30
for spec in ('mtp1', 'mtp4'):
    for fixture in ('pg19-512', 'wiki-2k'):
        for rep in range(1, 8):
            rows.append((fixture, 'auto', spec, 256, 'bf16', 'host-seed-device-suffix', 'timing', rep, 'AB' if rep % 2 else 'BA'))
assert len(rows) == 58
(out / 'plan.tsv').write_text(''.join('\t'.join(map(str, (f'{phase}-{index:02}-{fixture}-{spec}-{graph}-{kv}-{count}-{mode}-r{rep}', *row))) + '\n'
    for index, row in enumerate(rows) for fixture, graph, spec, count, kv, mode, phase, rep, order in [row]))
tools = root / 'candidate/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261017'
for name in ('stats.py', 'prompt_contract.py', 'report_gate.py', 'report_gate_models.py', 'report_gate_check.py', 'report_gate_parse.py'):
    shutil.copy2(tools / name, out / 'tools' / name)
(out / 'expected-cells.txt').write_text('\n'.join(f'{spec}-bf16,in={count}' for spec in ('mtp1', 'mtp4') for count in (512, 2048)) + '\n')
(out / 'boundaries.txt').write_text('Both sides OUR runtime. stats side ninfer=baseline, ours=candidate. No NInfer comparison.\nHistorical ttft_ms is target prefill first-token timing, NOT aligned request TTFT. full_request_ms is same-engine sequence wall, excluding load and memory sampling.\nCommitted output is a separate diagnostic metric, not accepted by historical report_gate. No supported gain for noisy/parity CIs. No phase-movement claim.\nNormal plan exactly 116 calls. Per call 900 seconds. Total deadline 12 hours. GPU0 only.\n')
bindings = [*root.glob('*-bundle/*'), *root.glob('*-source.tar'), root / 'common.patch', root / 'source-delta.json',
            Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer'), *out.glob('*.py'), *out.glob('*.sh'),
            *out.glob('*.tsv'), *out.glob('fixtures/*'), *out.glob('tools/*.py')]
with (out / 'input-bindings.sha256').open('w') as stream:
    subprocess.run(['sha256sum', *map(str, bindings)], stdout=stream, check=True)
print(f'Installed {len(rows)} pairs, 116 calls')
