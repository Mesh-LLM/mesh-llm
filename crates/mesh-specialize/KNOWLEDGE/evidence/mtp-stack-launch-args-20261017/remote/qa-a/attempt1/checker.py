# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2,<3"]
# ///
# How to run: python3 checker.py pair|final ROOT [TAG]
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, JsonValue, RootModel

EOS: Final = {248044, 248046}
PTX: Final = '0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e'
MODEL: Final = '74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82'


class Plan(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')
    tag: str
    fixture: str
    graph: str
    spec: str
    count: int
    kv: str
    mode: str
    phase: str
    rep: int
    order: str


def plans(out: Path) -> list[Plan]:
    names = tuple(Plan.model_fields)
    return [Plan.model_validate(dict(zip(names, line.split('\t'), strict=True)))
            for line in (out / 'plan.tsv').read_text().splitlines()]


def structural(value: JsonValue) -> JsonValue:
    match value:
        case dict():
            return {key: structural(item) for key, item in value.items()
                    if key not in {'committed_output_timing', 'decode_intervals'}
                    and key != 'phase_seconds' and 'seconds' not in key
                    and 'per_second' not in key and not key.endswith('_ms')}
        case list():
            return [structural(item) for item in value]
        case _:
            return value


def pair(out: Path, tag: str) -> None:
    plan = next(row for row in plans(out) if row.tag == tag)
    expected = [int(token) for token in (out / 'fixtures' / f'{plan.fixture}.txt').read_text().strip().split(',')]
    reports = []
    receipts = []
    for side in ('baseline', 'candidate'):
        stem = out / 'raw' / f'{tag}-{side}'
        assert int(stem.with_suffix('.rc').read_text()) == 0
        raw = RootModel[dict[str, JsonValue]].model_validate_json(stem.with_suffix('.json').read_text()).root
        assert raw['completed'] is True and raw['configured_capacity'] == 40960
        assert raw['prompt_token_ids'] == expected and raw['prompt_tokens'] == len(expected)
        assert raw['fixed_output_tokens'] == plan.count and len(raw['repetitions']) == 1
        assert raw['device']['ordinal'] == 0 and raw['ptx_sha256'] == PTX
        assert raw['model_source']['source_sha256'] == MODEL
        execution = raw['execution']
        assert execution['execution'] == 'stream' and execution['speculation_mode'] == plan.spec
        forward = execution['stream_forward']
        assert forward['kv_dtype'] == plan.kv
        assert raw['warmup']['speculation']['draft_token_mode'] == plan.mode
        rep = raw['repetitions'][0]
        tokens = rep['generated_token_ids']
        counters = rep['speculation']
        assert counters['draft_token_mode'] == plan.mode and counters['mode'] == plan.spec
        depth = int(plan.spec[-1])
        rounds = counters['rounds']
        assert counters['depth'] == depth
        assert len(counters['accepted_per_round']) == rounds
        assert all(0 <= count <= depth for count in counters['accepted_per_round'])
        assert sum(counters['accepted_per_round']) == counters['accepted']
        assert counters['verify_rows'] == counters['drafted'] + rounds
        assert counters['accepted'] <= counters['drafted'] <= depth * rounds
        assert counters['verify_argmax_chain_equal'] is True and counters['verify_chain_mismatched_rounds'] == 0
        discarded = counters['discarded_after_stop']
        assert len(tokens) + discarded == 1 + rounds + counters['accepted']
        assert rep['prefill_cursor_past'] == len(expected)
        assert rep['final_cursor_past'] == len(expected) + len(tokens) - 1 + discarded
        assert rep['decode_interval_count'] == len(tokens) - 1
        if plan.fixture.startswith('tokens-eos-'):
            assert counters['stop'] == 'eos' and counters['stopped'] is True
            assert tokens[-1] in EOS and not EOS.intersection(tokens[:-1]) and len(tokens) < plan.count
            if plan.fixture == 'tokens-eos-pending':
                assert len(expected) == 26 and len(tokens) == 1 and rounds == 0 and discarded == 0
            else:
                assert len(expected) == 25 and len(tokens) == 2 and rounds == 1
                assert discarded == depth
        else:
            assert counters['stop'] == 'none' and counters['stopped'] is False
            assert len(tokens) == plan.count and discarded == 0
        clock = rep['committed_output_timing']
        assert clock['contract'] == 'accepted-output-commit-wall-v1'
        assert clock['output_tokens'] == len(tokens) and clock['commit_groups'] == rounds + 1
        if len(tokens) == 1:
            assert clock['wall_seconds'] == 0 and clock['tokens_per_second'] is None
        else:
            assert math.isfinite(clock['wall_seconds']) and clock['wall_seconds'] > 0
            assert math.isclose(clock['tokens_per_second'], (len(tokens) - 1) / clock['wall_seconds'], rel_tol=1e-9)
            assert math.isclose(rep['decode_tokens_per_second'], (len(tokens) - 1) / rep['decode_total_seconds'], rel_tol=1e-9)
        graphs = {name: forward[name] for name in ('decode_graph', 'verify_graph')}
        for graph in graphs.values():
            assert graph['mode'] == ('off' if plan.graph == 'off' else 'on')
            if plan.graph == 'off':
                assert graph['captures'] == graph['launches'] == 0
        if plan.graph == 'auto' and plan.count >= 6 and rounds > 0:
            assert graphs['verify_graph']['captures'] > 0 and graphs['verify_graph']['launches'] > 0
        reports.append(structural({'prompt_token_ids': expected, 'repetitions': raw['repetitions'], 'warmup': raw['warmup']}))
        receipts.append({'side': side, 'mode': counters['draft_token_mode'], 'warmup_mode': raw['warmup']['speculation']['draft_token_mode'],
                         'output_tokens': len(tokens), 'rounds': rounds, 'discarded': discarded,
                         'clock': clock, 'graphs': graphs})
    assert reports[0] == reports[1], 'recursive non-timing identity mismatch'
    result = {'tag': tag, 'status': 'PASS', 'plan': plan.model_dump(), 'receipts': receipts}
    (out / 'checks' / f'{tag}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


def final(out: Path) -> None:
    rows = plans(out)
    passed = [row for row in rows if (out / 'checks' / f'{row.tag}.json').is_file()]
    calls = len(list((out / 'raw').glob('*.rc')))
    cleanup = json.loads((out / 'cleanup.json').read_text())
    result = {'identity_pairs': sum(row.phase == 'identity' for row in passed),
              'timing_pairs': sum(row.phase == 'timing' for row in passed), 'calls': calls,
              'planned_pairs': len(rows), 'cleanup': cleanup,
              'scope': 'both sides OUR runtime; host argument Vec removal, no GPU allocation claim',
              'performance_claim': 'Only a conservative CI excluding parity can support gain; phase movement alone cannot.',
              'verdict': 'PASS' if len(passed) == 58 and calls == 116 and cleanup['restored'] else 'FAIL'}
    (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    if result['verdict'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    action, directory, *rest = sys.argv[1:]
    match action:
        case 'pair':
            pair(Path(directory), rest[0])
        case 'final':
            final(Path(directory))
        case _:
            raise SystemExit('expected pair or final')
