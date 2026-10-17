#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["pydantic>=2,<3"]
# ///
# How to run: uv run qa-a-checker.py pair|final ROOT [TAG]
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, RootModel

EOS: Final = {248044, 248046}


class Timing(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    contract: Literal["accepted-output-commit-wall-v1"]
    output_tokens: int
    commit_groups: int
    wall_seconds: float
    tokens_per_second: float | None


class Repetition(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="allow")
    generated_token_ids: list[int]
    final_cursor_past: int
    prefill_cursor_past: int
    committed_output_timing: Timing | None = None


class Bench(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="allow")
    completed: Literal[True]
    configured_capacity: Literal[40960]
    prompt_token_ids: list[int]
    fixed_output_tokens: int
    repetitions: list[Repetition]


def structural(value: JsonValue) -> JsonValue:
    """Remove only timing-valued fields, preserving all counters and histories."""
    match value:
        case dict():
            return {key: structural(item) for key, item in value.items()
                    if key != "committed_output_timing" and key != "decode_intervals"
                    and "seconds" not in key and "per_second" not in key and not key.endswith("_ms")}
        case list():
            return [structural(item) for item in value]
        case _:
            return value


def pair(out: Path, tag: str) -> None:
    fixture, graph, spec, limit, kv = next(line.split("\t")[1:] for line in (out / "plan.tsv").read_text().splitlines() if line.split("\t")[0] == tag)
    limit = int(limit)
    reports = []
    parsed = []
    for build in ("control", "instrumented"):
        stem = out / "raw" / f"{tag}-{build}"
        rc = int(stem.with_suffix(".rc").read_text())
        raw = RootModel[dict[str, JsonValue]].model_validate_json(stem.with_suffix(".json").read_text()).root
        if limit == 1:
            assert rc != 0 and raw["completed"] is False
            assert raw["error"] == "benchmark request exceeds bounds"
            continue
        assert rc == 0
        bench = Bench.model_validate(raw)
        expected = [int(token) for token in (out / "fixtures" / f"{fixture}.txt").read_text().strip().split(",")]
        assert bench.prompt_token_ids == expected
        assert bench.fixed_output_tokens == limit and len(bench.repetitions) == 1
        assert raw["device"]["ordinal"] == 0
        assert raw["execution"]["execution"] == "stream"
        for rep, rep_raw in zip(bench.repetitions, raw["repetitions"], strict=True):
            tokens = rep.generated_token_ids
            assert rep.prefill_cursor_past == len(expected)
            discarded = 0
            rounds = 0
            if spec != "off":
                counters = rep_raw["speculation"]
                rounds = counters["rounds"]
                assert len(counters["accepted_per_round"]) == rounds
                assert sum(counters["accepted_per_round"]) == counters["accepted"]
                discarded = counters["discarded_after_stop"]
                assert counters["mode"] == spec
                if fixture.startswith("tokens-eos-"):
                    assert counters["stop"] == "eos" and counters["stopped"] is True
                    assert tokens[-1] in EOS and not EOS.intersection(tokens[:-1])
                    assert len(tokens) < limit
                else:
                    assert counters["stopped"] is False and len(tokens) == limit
                if fixture == "tokens-eos-pending":
                    assert len(tokens) == 1 and rounds == 0 and discarded == 0
            else:
                assert len(tokens) == limit
            assert rep.final_cursor_past == len(expected) + len(tokens) - 1 + discarded
            if build == "control":
                assert "committed_output_timing" not in rep_raw
            else:
                timing = rep.committed_output_timing
                assert timing is not None
                assert timing.output_tokens == len(tokens)
                assert 1 <= timing.commit_groups <= len(tokens)
                assert timing.commit_groups == (len(tokens) if spec == "off" else rounds + 1)
                if len(tokens) == 1:
                    assert timing.wall_seconds == 0 and timing.tokens_per_second is None
                else:
                    assert math.isfinite(timing.wall_seconds) and timing.wall_seconds > 0
                    assert timing.tokens_per_second is not None
                    assert math.isclose(timing.tokens_per_second, (len(tokens) - 1) / timing.wall_seconds, rel_tol=1e-9, abs_tol=1e-9)
        reports.append(structural({"prompt_token_ids": raw["prompt_token_ids"], "repetitions": raw["repetitions"]}))
        parsed.append(bench)
    if limit != 1:
        assert reports[0] == reports[1], "non-timing repetition structure differs"
    receipt = {"tag": tag, "status": "PASS", "invalid_probe": limit == 1,
               "structural_comparison": "all repetition fields except numeric timing fields and additive timing object",
               "graph": graph, "kv": kv}
    (out / "checks" / f"{tag}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


def final(out: Path) -> None:
    cases = []
    for line in (out / "plan.tsv").read_text().splitlines():
        tag = line.split("\t")[0]
        check = out / "checks" / f"{tag}.json"
        for build in ("control", "instrumented"):
            stem = out / "raw" / f"{tag}-{build}"
            rcfile = stem.with_suffix(".rc")
            status = "NOTRUN"
            if rcfile.exists():
                status = "PASS" if check.exists() else "FAIL"
            cases.append({"case": stem.name, "status": status, "rc": int(rcfile.read_text()) if rcfile.exists() else None})
    counts = {state: sum(case["status"] == state for case in cases) for state in ("PASS", "FAIL", "NOTRUN")}
    cleanup = json.loads((out / "cleanup.json").read_text())
    verdict = "PASS" if counts == {"PASS": 106, "FAIL": 0, "NOTRUN": 0} and cleanup["restored"] else "FAIL"
    (out / "comparison.json").write_text(json.dumps({"cases": cases, "counts": counts}, indent=2) + "\n")
    receipt = {"verdict": verdict, "counts": counts, "gpu_qa_only": True,
               "linux_clippy": "baselineFAIL, identical warning-denied failure preserved in parent-result.json",
               "scope": "same-engine additive accepted-output timer QA; no cross-engine qualification, gain or overhead claim",
               "cleanup": cleanup}
    (out / "result.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    if verdict != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    action, directory, *rest = sys.argv[1:]
    match action:
        case "pair":
            pair(Path(directory), rest[0])
        case "final":
            final(Path(directory))
        case _:
            raise SystemExit("expected pair or final")
