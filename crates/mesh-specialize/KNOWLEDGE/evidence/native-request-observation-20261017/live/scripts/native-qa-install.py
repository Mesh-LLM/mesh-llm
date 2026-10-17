# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 -B native-qa-install.py ROOT
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
out = root / 'native-qa-a'
assert {path.name for path in out.iterdir()} == {'scripts'}
for directory in ('collector', 'tools', 'frozen', 'raw', 'checks', 'originals'):
    (out / directory).mkdir()
evidence = root / 'candidate/crates/mesh-specialize/KNOWLEDGE/evidence'
for directory, source in [('collector', evidence / 'committed-output-collector-20261017'),
                          ('tools', evidence / 'matched-runner-20261017')]:
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, out / directory / path.name)
frozen = Path('/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/item26-b/frozen')
for path in frozen.iterdir():
    if path.is_file():
        shutil.copy2(path, out / 'frozen' / path.name)
sys.path.insert(0, str(out / 'tools'))
import prompt_contract
prompts = json.loads((out / 'frozen/matched-prompts.json').read_text())['prompts']
prompt = next(item for item in prompts if item['name'] == 'pg19-512')
assert len(prompt['tokens']) == prompt['token_count'] == 512
assert prompt_contract.render(prompt['user_text']) == prompt['rendered_prompt']
(out / 'frozen/pg19-512.txt').write_text(','.join(map(str, prompt['tokens'])))
digest = hashlib.sha256(b''.join(token.to_bytes(4, 'little') for token in prompt['tokens'])).hexdigest()
bindings = prompt_contract.bind_inputs([{'name': 'pg19-512', 'length': 512,
    'tokens_sha256_le_u32': digest}], prompts)
(out / 'frozen/inputs.json').write_text(json.dumps(bindings, indent=2))
for mode in ('off', 'mtp4'):
    expected = {'mode': mode, 'kv': 'bf16', 'capacity': 40960, 'prompt_tokens': 512,
        'requested_output_tokens': 256, 'prompt_token_ids_sha256_le_u32': digest,
        'model_sha256': '74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82',
        'ptx_sha256': '0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e'}
    (out / 'frozen' / f'expect-ours-{mode}.json').write_text(json.dumps(expected, indent=2))
    for rep in (1, 2):
        args = __import__('argparse').Namespace(source=out / 'frozen/ninfer-plan.json',
            inputs=out / 'frozen/inputs.json', names='pg19-512', mode={'off': 'mtp0', 'mtp4': 'mtp4'}[mode],
            rep=rep, port=18235)
        plan, mapping = prompt_contract.matched_plan(args)
        prefix = out / 'frozen' / f'ninfer-{mode}-r{rep}'
        prefix.with_suffix('.plan.json').write_text(json.dumps(plan, indent=2))
        prefix.with_suffix('.map.json').write_text(json.dumps(mapping, indent=2))
originals = [*root.glob('*-inputs.json'), *root.glob('*-post-bindings.log'),
    root / 'RESULTS.md', root / 'SEAL-NOTE.md', root / 'source-delta.json',
    root / 'final-receipts.sha256', root / 'parent-head.txt',
    *root.glob('*-bundle/*'), *root.glob('*-source.tar'), *frozen.iterdir()]
for side in ('candidate', 'cleanHEAD'):
    manifest = json.loads((root / f'{side}-inputs.json').read_text())
    for name, expected in manifest.items():
        path = root / side / name
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, str(path)
    for name in ('resident_model_bench.rs', 'resident_model_bench/speculation.rs',
                 'stream_forward/speculation/bench.rs'):
        source = root / side / 'crates/mesh-specialize/src/kernels/cuda' / name
        target = out / 'originals' / side / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        originals.append(source)
for directory in ('collector', 'tools'):
    source = evidence / {'collector': 'committed-output-collector-20261017', 'tools': 'matched-runner-20261017'}[directory]
    originals.extend(path for path in source.iterdir() if path.is_file())
ninfer = Path('/home/ndizazzo/dev/oss/ninfer')
shutil.copytree(ninfer / 'src', out / 'originals/ninfer-src')
shutil.copy2(ninfer / 'apps/serve/main.cpp', out / 'originals/ninfer-main.cpp')
originals.extend(path for path in (ninfer / 'src').rglob('*') if path.is_file())
originals.append(ninfer / 'apps/serve/main.cpp')
model = Path('/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer')
serve = ninfer / 'build/apps/ninfer-serve'
driver = Path('/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/bundle/xtask')
originals.extend((model, serve, driver))
pins = {root / 'candidate-bundle/xtask': 'ac0dced59938437ed5910add8470d36141599e8f9bf78474f9f51131ece292c6',
    root / 'cleanHEAD-bundle/xtask': '78b93bb13007856bf5e749e8d976dae1faa8ee2f79ccf0236416a05ff5f44743',
    model: '74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82',
    serve: 'c2c9c7e625270a102c75779fafb7ceb6e11ef493d6b72b152bbd84669ec6050d',
    driver: 'e480510f5197c7349d32246f38246307850bbc11bfdc3d59abc41594864cdff1'}
for side in ('candidate', 'cleanHEAD'):
    pins[root / f'{side}-bundle/probes.ptx'] = '0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e'
manifest = {}
for path in sorted(set(originals)):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if path in pins:
        assert actual == pins[path], str(path)
    manifest[str(path)] = actual
(out / 'original-bindings.json').write_text(json.dumps(manifest, indent=2))
snapshot = {}
for path in sorted(out.rglob('*')):
    if path.is_file():
        with path.open('rb') as stream:
            snapshot[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
(out / 'installed-bindings.json').write_text(json.dumps(snapshot, indent=2))
(out / 'scope.txt').write_text('Diagnostic only. 4 identity calls plus 8 cross-engine samples. Two AB then BA pairs per mode. BF16, stream, auto graphs, output256, capacity40960. No retry or short-output normalization. Candidate full-prompt warmup 2 plain or 6 MTP4; NInfer mandatory hi4 plus matching full-prompt warmup. Startup work unequal. Ours plain includes session release/context drain/report construction/memory sampling; MTP aliases existing outer sequence wall. NInfer total-prepare excludes final reset and startup arena/program/runtime preparation. Supplied joins prove neither server token IDs nor binary-source correspondence. No gain, CI, equivalence, allocation-cost, TTFT/HTTP, or historical gate qualification. Item25/fullmatrix remain OPEN. Prior failures untouched.\n')
print(out, flush=True)
