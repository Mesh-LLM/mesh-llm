#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: python3 stats.py --help (or uv run stats.py --help).
# noqa: SIZE_OK
# Pinned collector/statistics baseline kept together to make historical formulas auditable.
"""Matched ours-vs-NInfer benchmark helpers (python3 stdlib only).

Subcommands (see README.md for boundaries and gaps):
  tokens         derive token inputs from matched-prompts.json
  ninfer-plan    build a `xtask specialize baseline` plan plus a cell map sidecar
  sample-ours    append one JSONL sample from a qwen-model-bench / qwen-chunked-bench report
  sample-ninfer  append JSONL samples from one baseline output dir + server request log
  report         paired statistics -> markdown + JSON
  --selftest     synthetic-data checks of the statistics and verdict rules

Copied from matched-runner-20261011; new prompt checks live in prompt_contract.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import struct
import sys
from pathlib import Path
from prompt_contract import bind_inputs, check_ours_prompt, check_ninfer_prompt, matched_plan

SCHEMA = "matched-sample-v1"
OUTPUT_TOKENS = 256
EXPECTED_MODEL_SHA = "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"
REGRESSION_TOLERANCE = 0.03
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 1393
# metric -> (better direction, gates the cell verdict by default)
METRICS = {
    "target_prefill_ms": ("lower", True),
    "ttft_ms": ("lower", True),
    "decode_tok_s": ("higher", True),
    "full_request_ms": ("lower", True),
    "draft_prefill_ms": ("lower", False),
    "mtp_round_ms": ("lower", False),
    "peak_mem_mib": ("lower", False),
    "graph_captures": ("info", False),
    "graph_replays": ("info", False),
    "alloc_count": ("info", False),
    "transfer_count": ("info", False),
    "sync_count": ("info", False),
}
# Two-sided 95% Student t quantiles, df 1..30.
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
       2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t95(df: int) -> float:
    if df <= 30:
        return T95[df - 1]
    return 2.000 if df <= 60 else 1.980 if df <= 120 else 1.960


def token_sha256(tokens: list[int]) -> str:
    """Same encoding as qwen-chunked-bench input_tokens_sha256: concatenated LE u32."""
    return hashlib.sha256(b"".join(struct.pack("<I", t) for t in tokens)).hexdigest()


def dig(obj, *path):
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def scaled(value, factor):
    return None if value is None else value * factor


def append_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def peak_mib(mem_log: str | None):
    if not mem_log or not Path(mem_log).is_file():
        return None
    values = [float(v) for v in Path(mem_log).read_text().split() if v.replace(".", "", 1).isdigit()]
    return max(values) if values else None


# ---------------------------------------------------------------- tokens
def cmd_tokens(args) -> int:
    prompts = json.loads(Path(args.matched).read_text())["prompts"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    manifest = []
    for target in args.targets.split():
        name, length = target.split(":")
        length = int(length)
        exact = [p for p in prompts if p["name"] == name and p["token_count"] == length]
        if exact:
            tokens, method = list(exact[0]["tokens"]), "exact matched-prompts entry"
        else:
            raise SystemExit(f"{name}: no exact matched prompt of length {length}")
        if len(tokens) != length:
            raise SystemExit(f"{name}: expected {length} tokens, got {len(tokens)}")
        (out / f"{name}.json").write_text(json.dumps(tokens))
        (out / f"{name}.txt").write_text(",".join(map(str, tokens)))
        legacy = Path(args.work_dir) / f"tokens-{name}.txt" if args.work_dir else None
        legacy_equal = None
        if legacy and legacy.is_file():
            legacy_equal = [int(x) for x in legacy.read_text().strip().split(",")] == tokens
            if not legacy_equal:
                raise SystemExit(f"{legacy} disagrees with matched-prompts.json for {name}")
        manifest.append({"name": name, "length": length, "method": method,
                         "derived": not exact, "chat_text_available": bool(exact),
                         "legacy_tokens_file_equal": legacy_equal,
                         "tokens_sha256_le_u32": token_sha256(tokens)})
    manifest = bind_inputs(manifest, prompts)
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))
    return 0


# ---------------------------------------------------------------- ninfer plan
def cmd_ninfer_plan(args) -> int:
    plan, cell_map = matched_plan(args)
    Path(args.out_plan).write_text(json.dumps(plan, indent=2))
    Path(args.out_map).write_text(json.dumps(cell_map, indent=2))
    return 0


# ---------------------------------------------------------------- samples
def base_sample(args, side: str, cell: str, input_tokens: int) -> dict:
    return {"schema": SCHEMA, "side": side, "cell": cell, "kv": args.kv, "mode": args.mode,
            "input_tokens": input_tokens, "rep": args.rep, "order": args.order,
            "position": args.position, "status": "failed", "valid": False, "reasons": [],
            "metrics": {m: None for m in METRICS}, "info": {}, "env": args.env}


def ours_metrics(report: dict, kind: str) -> tuple[dict, dict, list[str]]:
    reasons: list[str] = []
    reps = report.get("repetitions") or [{}]
    rep = reps[0]
    if kind == "model":
        forward = dig(report, "execution", "stream_forward") or {}
        spec = rep.get("speculation") or {}
        rounds = spec.get("rounds")
        decode_s = rep.get("decode_total_seconds")
        metrics = {
            "target_prefill_ms": scaled(rep.get("prefill_seconds"), 1000),
            # prefill_seconds includes final logits + first greedy token (report.profile).
            "ttft_ms": scaled(rep.get("prefill_seconds"), 1000),
            "draft_prefill_ms": scaled(rep.get("draft_prefill_seconds"), 1000),
            "decode_tok_s": rep.get("decode_including_draft_prefill_tokens_per_second",
                                    rep.get("decode_tokens_per_second")),
            "mtp_round_ms": decode_s * 1000 / rounds if rounds and decode_s else None,
            "full_request_ms": scaled(rep.get("sequence_wall_seconds"), 1000),
        }
        model_sha = dig(report, "model_source", "source_sha256")
        info = {"speculation_mode": dig(report, "execution", "speculation_mode"),
                "acceptance_rate": spec.get("acceptance_rate"),
                "accepted": spec.get("accepted"), "drafted": spec.get("drafted"),
                "verify_argmax_chain_equal": spec.get("verify_argmax_chain_equal"),
                "decode_excl_draft_prefill_tok_s": rep.get("decode_tokens_per_second"),
                "prefill_first_token_included": dig(report, "profile",
                                                    "prefill_includes_final_logits_and_first_greedy_token")}
        if spec.get("verify_argmax_chain_equal") is False:
            reasons.append("verify_argmax_chain_equal=false")
    else:
        forward = report.get("stream_forward") or {}
        metrics = {
            "target_prefill_ms": scaled(rep.get("prefill_wall_seconds"), 1000),
            # First token is emitted by prefill (decode_interval_count == outputs - 1).
            "ttft_ms": scaled(rep.get("prefill_wall_seconds"), 1000),
            "draft_prefill_ms": None, "mtp_round_ms": None,
            "decode_tok_s": rep.get("decode_tokens_per_second"),
            "full_request_ms": scaled(rep.get("sequence_wall_seconds"), 1000),
        }
        model_sha = dig(report, "source_checkpoint", "revision")
        info = {"partition_check_passed": dig(report, "partition_check", "passed"),
                "decode_interval_count": rep.get("decode_interval_count")}
    graphs = [forward.get("decode_graph") or {}, forward.get("verify_graph") or {}]
    metrics["graph_captures"] = sum(g.get("captures", 0) for g in graphs) if any(graphs) else None
    metrics["graph_replays"] = sum(g.get("replays", 0) for g in graphs) if any(graphs) else None
    info.update({"kv_dtype": forward.get("kv_dtype"), "configured_capacity": report.get("configured_capacity"),
                 "model_sha256": model_sha, "ptx_sha256": report.get("ptx_sha256"),
                 "arena_bytes": forward.get("arena_bytes"),
                 "generated_tokens": len(rep.get("generated_token_ids") or [])})
    if model_sha != EXPECTED_MODEL_SHA:
        reasons.append(f"model sha {model_sha} != expected")
    if info["generated_tokens"] != OUTPUT_TOKENS:
        reasons.append(f"generated {info['generated_tokens']} tokens")
    return metrics, info, reasons


def cmd_sample_ours(args) -> int:
    sample = base_sample(args, "ours", args.cell, args.input_tokens)
    sample["source"] = {"report": args.report, "rc": args.rc, "kind": args.kind}
    if args.unsupported:
        sample.update(status="unsupported", reasons=[args.unsupported])
    elif args.rc != 0 or not Path(args.report).is_file():
        sample["reasons"] = [f"exit {args.rc}"]
    else:
        report = json.loads(Path(args.report).read_text())
        if report.get("completed") is False or report.get("status") == "failed":
            sample["reasons"] = [f"report error: {report.get('error')}"]
        else:
            metrics, info, reasons = ours_metrics(report, args.kind)
            reasons.extend(check_ours_prompt(report, args))
            info["metric_boundary"] = "historical-v1; see AUDIT.md finding 7, not aligned end-to-end"
            if report.get("prompt_tokens") != args.input_tokens:
                reasons.append(f"prompt_tokens {report.get('prompt_tokens')} != {args.input_tokens}")
            if args.expect_kv and info.get("kv_dtype") != args.expect_kv:
                reasons.append(f"kv_dtype {info.get('kv_dtype')} != {args.expect_kv}")
            if args.expect_capacity is not None:
                capacity = info.get("configured_capacity")
                if type(capacity) is not int:
                    reasons.append(f"configured_capacity {capacity!r} is not an integer")
                elif capacity != args.expect_capacity:
                    reasons.append(f"configured_capacity {capacity} != {args.expect_capacity}")
            metrics["peak_mem_mib"] = peak_mib(args.mem_log)
            sample.update(status="ok", valid=not reasons, reasons=reasons, info=info)
            sample["metrics"].update(metrics)
    append_jsonl(args.out, [sample])
    return 0


def ninfer_metrics(trial: dict, done: dict) -> tuple[dict, dict]:
    timings = dig(trial, "observation", "timings") or {}
    secs = done.get("timings_seconds") or {}
    spec = done.get("speculative") or {}
    predicted_n, predicted_ms = timings.get("predicted_n"), timings.get("predicted_ms")
    completion = dig(done, "result", "completion_tokens")
    rounds = spec.get("rounds")
    metrics = {
        "target_prefill_ms": scaled(secs.get("prefill"), 1000),
        "ttft_ms": scaled(secs.get("ttft"), 1000),
        "draft_prefill_ms": None,
        # Engine boundary: tokens after the first, over engine decode seconds (prefill emits token 1).
        "decode_tok_s": (completion - 1) / secs["decode"] if completion and secs.get("decode") else None,
        "mtp_round_ms": secs["decode"] * 1000 / rounds if rounds and secs.get("decode") else None,
        "full_request_ms": scaled(secs.get("total"), 1000),
        "graph_captures": None, "graph_replays": None,
        "alloc_count": None, "transfer_count": None, "sync_count": None,
    }
    result = done.get("result") or {}
    info = {"client_predicted_decode_tok_s": (predicted_n - 1) / (predicted_ms / 1000)
            if predicted_n and predicted_ms else None,
            "prepare_ms": scaled(secs.get("prepare"), 1000), "server_prompt_ms": timings.get("prompt_ms"), "client_first_visible_ms":
            dig(trial, "observation", "first_visible_ms"), "client_total_ms": dig(trial, "observation", "total_ms"),
            "accepted": spec.get("accepted_tokens"), "drafted": spec.get("drafted_tokens"),
            "finish_reason": result.get("finish_reason"), "prompt_tokens": result.get("prompt_tokens"),
            "completion_tokens": result.get("completion_tokens"),
            "prefix_cache_hit_tokens": result.get("prefix_cache_hit_tokens"),
            "sampling": dig(done, "request", "sampling")}
    return metrics, info


def cmd_sample_ninfer(args) -> int:
    cell_map = json.loads(Path(args.map).read_text())
    log = Path(args.request_log)
    done_events = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
    done_events = [e for e in done_events if e.get("event") == "request_done"]
    event_count = len(done_events)
    warmup_event = done_events[0] if done_events else {}
    done_events = done_events[1:]  # exactly one explicit full-prompt warmup
    rows = []
    for index, entry in enumerate(cell_map):
        cell = f"{args.cell_prefix},in={entry['input_tokens']}"
        sample = base_sample(args, "ninfer", cell, entry["input_tokens"])
        trial_path = Path(args.out_dir) / f"trial-{entry['id']}.json"
        sample["source"] = {"trial": str(trial_path), "request_log": str(log), "rc": args.rc}
        trial = json.loads(trial_path.read_text()) if trial_path.is_file() else None
        done = done_events[index] if index < len(done_events) else None
        if trial is None or done is None or trial.get("error"):
            sample["reasons"] = [f"missing trial/log (rc {args.rc}) {trial and trial.get('error')}"]
            rows.append(sample)
            continue
        metrics, info = ninfer_metrics(trial, done)
        metrics["peak_mem_mib"] = peak_mib(args.mem_log)
        reasons = check_ninfer_prompt(trial, entry)
        warmup_path = Path(args.out_dir) / "trial-warmup.json"
        warmup_trial = json.loads(warmup_path.read_text()) if warmup_path.is_file() else {}
        if warmup_trial.get("error") or not warmup_trial:
            reasons.append("missing or failed full-prompt warmup")
        expected_warmup = dict(entry["request_body"], max_tokens=entry["warmup_output_tokens"])
        if warmup_trial.get("request_body") != expected_warmup:
            reasons.append("warmup request differs from matched policy")
        warmup_result = warmup_event.get("result") or {}
        if (warmup_result.get("prompt_tokens") != entry["input_tokens"] or
                warmup_result.get("completion_tokens") != entry["warmup_output_tokens"]):
            reasons.append("warmup prompt/output count mismatch")
        if args.rc != 0:
            reasons.append(f"baseline exit {args.rc}")
        if event_count != len(cell_map) + 1:
            reasons.append(f"request_done count {event_count}, expected {len(cell_map) + 1}")
        sampling = info.get("sampling") or {}
        if any(sampling.get(key) != 0 for key in ("temperature", "presence_penalty", "frequency_penalty")):
            reasons.append("resolved sampling not greedy with zero penalties")
        info["prompt_identity"] = "DOCUMENTED-LIMIT: counts and rendered-text SHA; server IDs unavailable"
        info["rendered_prompt_sha256"] = entry["rendered_prompt_sha256"]
        if info["prompt_tokens"] != entry["input_tokens"]:
            reasons.append(f"server prompt_tokens {info['prompt_tokens']} != {entry['input_tokens']}")
        if info["completion_tokens"] != OUTPUT_TOKENS:
            reasons.append(f"completion_tokens {info['completion_tokens']}")
        if info["prefix_cache_hit_tokens"]:
            reasons.append("prefix cache hit")
        sample.update(status="ok", valid=not reasons, reasons=reasons, info=info)
        sample["metrics"].update(metrics)
        rows.append(sample)
    append_jsonl(args.out, rows)
    return 0


# ---------------------------------------------------------------- statistics
def bootstrap_ci(ratios: list[float], rng: random.Random) -> tuple[float, float]:
    n = len(ratios)
    stats = sorted(statistics.median(rng.choices(ratios, k=n)) for _ in range(BOOTSTRAP_RESAMPLES))
    return stats[int(0.025 * BOOTSTRAP_RESAMPLES)], stats[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]


def t_ci(ratios: list[float]) -> tuple[float, float]:
    logs = [math.log(r) for r in ratios]
    half = t95(len(logs) - 1) * statistics.stdev(logs) / math.sqrt(len(logs))
    mean = statistics.fmean(logs)
    return math.exp(mean - half), math.exp(mean + half)


def verdict(direction: str, ratio: float, lo: float, hi: float) -> str:
    """Rules in 'goodness' space g (g>1 = ours better): PASS if median g>=1 and the
    CI lower bound >= 1-3%; FAIL if the whole CI is below 1; otherwise parity."""
    if direction == "info":
        return "info"
    g, g_lo, g_hi = (ratio, lo, hi) if direction == "higher" else (1 / ratio, 1 / hi, 1 / lo)
    if g >= 1 and g_lo >= 1 - REGRESSION_TOLERANCE:
        return "PASS"
    return "FAIL" if g_hi < 1 else "parity"


def analyze_metric(metric: str, pairs: list[tuple[dict, dict]], rng: random.Random, gating: bool) -> dict:
    direction = METRICS[metric][0]
    ours = [o["metrics"][metric] for o, _ in pairs if o["metrics"][metric] is not None]
    theirs = [n["metrics"][metric] for _, n in pairs if n["metrics"][metric] is not None]
    usable = [(o["metrics"][metric], n["metrics"][metric]) for o, n in pairs
              if o["metrics"][metric] is not None and n["metrics"][metric] is not None]
    row = {"metric": metric, "direction": direction, "gating": gating, "n": len(usable),
           "ours_median": statistics.median(ours) if ours else None,
           "ninfer_median": statistics.median(theirs) if theirs else None,
           "ratio": None, "boot_ci": None, "t_ci": None}
    if not ours and not theirs:
        row["verdict"] = "FAIL" if gating else "n/a"
        row["note"] = "metric unavailable on both sides"
        return row
    if not usable:
        row["verdict"] = "FAIL" if gating else "gap"
        row["note"] = "metric unavailable on one side"
        return row
    ratios = [o / n for o, n in usable if n > 0 and o > 0]
    if len(ratios) < 2:
        row["verdict"] = "FAIL" if gating else "insufficient"
        row["note"] = "fewer than 2 positive pairs"
        return row
    row["ratio"] = statistics.median(ratios)
    row["boot_ci"] = bootstrap_ci(ratios, rng)
    row["t_ci"] = t_ci(ratios)
    lo = min(row["boot_ci"][0], row["t_ci"][0])
    hi = max(row["boot_ci"][1], row["t_ci"][1])
    row["verdict"] = verdict(direction, row["ratio"], lo, hi)
    return row


def analyze(samples: list[dict], expected_cells: list[str], gating: set[str]) -> dict:
    rng = random.Random(BOOTSTRAP_SEED)
    cells = sorted(set(expected_cells) | {s["cell"] for s in samples})
    by_key = {(s["cell"], s["rep"], s["side"]): s for s in samples if s["status"] == "ok" and s["valid"]}
    report = {"schema": "matched-report-v1", "tolerance": REGRESSION_TOLERANCE,
              "bootstrap": {"resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED}, "cells": []}
    for cell in cells:
        reps = sorted({s["rep"] for s in samples if s["cell"] == cell})
        pairs = [(by_key[(cell, r, "ours")], by_key[(cell, r, "ninfer")]) for r in reps
                 if (cell, r, "ours") in by_key and (cell, r, "ninfer") in by_key]
        reasons = sorted({f"{s['side']}:{s['status']}:{';'.join(s['reasons'])}" for s in samples
                          if s["cell"] == cell and (s["status"] != "ok" or not s["valid"])})
        entry = {"cell": cell, "pairs": len(pairs), "excluded": reasons, "metrics": []}
        if not pairs:
            entry["verdict"] = "FAIL"
            entry["note"] = "missing cell: no valid (ours, ninfer) pair"
        else:
            for metric in METRICS:
                row = analyze_metric(metric, pairs, rng, metric in gating)
                entry["metrics"].append(row)
            gated = [r["verdict"] for r in entry["metrics"] if r["gating"]]
            entry["verdict"] = "FAIL" if "FAIL" in gated else "parity" if "parity" in gated else "PASS"
        report["cells"].append(entry)
    return report


def fmt(value, digits=3):
    if value is None:
        return "null"
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(fmt(v, 4) for v in value) + "]"
    return f"{value:.{digits}f}"


def markdown(report: dict) -> str:
    lines = ["Historical-v1 timing boundaries retained. TTFT and full_request are not aligned end-to-end; see AUDIT.md finding 7.",
             "Prompt identity is counts + rendered-text SHA, not server token-ID proof. A gate PASS is not full item-26 qualification.",
             "", "| Cell | Pairs | Verdict | Note |", "|---|---:|---|---|"]
    for c in report["cells"]:
        lines.append(f"| {c['cell']} | {c['pairs']} | {c['verdict']} | {c.get('note', '')} |")
    lines += ["", "| Cell | Metric | n | Ours median | NInfer median | Ratio ours/ninfer | Bootstrap 95% CI | t 95% CI (log) | Verdict |",
              "|---|---|---:|---:|---:|---:|---|---|---|"]
    for c in report["cells"]:
        for r in c["metrics"]:
            flag = "" if r["gating"] else " (info)"
            lines.append(f"| {c['cell']} | {r['metric']}{flag} | {r['n']} | {fmt(r['ours_median'])} | "
                         f"{fmt(r['ninfer_median'])} | {fmt(r['ratio'], 4)} | {fmt(r['boot_ci'])} | "
                         f"{fmt(r['t_ci'])} | {r['verdict']} |")
    return "\n".join(lines) + "\n"


def cmd_report(args) -> int:
    samples = [json.loads(line) for line in Path(args.jsonl).read_text().splitlines() if line.strip()]
    expected = Path(args.expect_cells).read_text().split() if args.expect_cells else []
    gating = set(args.gating.split(",")) if args.gating else {m for m, (_, g) in METRICS.items() if g}
    unknown = gating - set(METRICS)
    if unknown:
        raise SystemExit(f"unknown gating metrics: {sorted(unknown)}")
    report = analyze(samples, expected, gating)
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    Path(args.out_md).write_text(markdown(report))
    print(markdown(report))
    return 0


# ---------------------------------------------------------------- selftest
def synthetic(cell: str, side: str, rep: int, decode: float, ttft: float) -> dict:
    metrics = {m: None for m in METRICS}
    metrics.update(decode_tok_s=decode, ttft_ms=ttft, target_prefill_ms=ttft * 0.9, full_request_ms=ttft + 256e3 / decode)
    return {"schema": SCHEMA, "side": side, "cell": cell, "rep": rep, "status": "ok", "valid": True,
            "reasons": [], "metrics": metrics}


def selftest() -> int:
    rng = random.Random(7)
    samples = []
    # (cell, ours scale on decode & 1/scale on latency, noise)
    plan = {"better": (1.10, 0.005), "equal": (1.00, 0.03), "worse": (0.90, 0.005), "slightly_worse": (0.99, 0.002)}
    for cell, (scale, noise) in plan.items():
        for rep in range(1, 8):
            base_decode, base_ttft = 100 * (1 + rng.gauss(0, 0.01)), 50 * (1 + rng.gauss(0, 0.01))
            samples.append(synthetic(cell, "ninfer", rep, base_decode, base_ttft))
            samples.append(synthetic(cell, "ours", rep, base_decode * scale * (1 + rng.gauss(0, noise)),
                                     base_ttft / scale * (1 + rng.gauss(0, noise))))
    samples.append(synthetic("only_ours", "ours", 1, 100, 50))
    failed = dict(synthetic("invalid", "ninfer", 1, 100, 50), valid=False)
    samples += [failed, synthetic("invalid", "ours", 1, 100, 50)]
    gating = {"decode_tok_s", "ttft_ms", "target_prefill_ms", "full_request_ms"}
    report = analyze(samples, ["never_run"], gating)
    got = {c["cell"]: c["verdict"] for c in report["cells"]}
    want = {"better": "PASS", "equal": "parity", "worse": "FAIL", "slightly_worse": "FAIL",
            "only_ours": "FAIL", "invalid": "FAIL", "never_run": "FAIL"}
    checks = [(got == want, f"verdicts {got} != {want}")]
    better = next(c for c in report["cells"] if c["cell"] == "better")
    decode = next(r for r in better["metrics"] if r["metric"] == "decode_tok_s")
    ttft = next(r for r in better["metrics"] if r["metric"] == "ttft_ms")
    checks += [
        (1.08 < decode["ratio"] < 1.12, f"decode ratio {decode['ratio']}"),
        (decode["boot_ci"][0] <= decode["ratio"] <= decode["boot_ci"][1], "ratio outside bootstrap CI"),
        (ttft["ratio"] < 1 and ttft["verdict"] == "PASS", "latency direction"),
        (next(r for r in better["metrics"] if r["metric"] == "draft_prefill_ms")["verdict"] == "n/a", "n/a metric"),
        (verdict("higher", 1.0, 0.975, 1.02) == "PASS", "edge PASS at -2.5%"),
        (verdict("higher", 1.01, 0.96, 1.05) == "parity", "wide CI parity"),
        (verdict("lower", 1.05, 1.02, 1.08) == "FAIL", "latency regression FAIL"),
        (abs(t95(6) - 2.447) < 1e-9, "t table"),
        (token_sha256([1]) == hashlib.sha256(b"\x01\x00\x00\x00").hexdigest(), "token hash encoding"),
    ]
    again = analyze(samples, ["never_run"], gating)
    checks.append((json.dumps(again) == json.dumps(report), "bootstrap not deterministic"))
    markdown(report)
    failures = [msg for ok, msg in checks if not ok]
    for msg in failures:
        print(f"selftest FAIL: {msg}", file=sys.stderr)
    print("selftest " + ("FAILED" if failures else f"passed ({len(checks)} checks)"))
    return 1 if failures else 0


# ---------------------------------------------------------------- CLI
def sample_args(p: argparse.ArgumentParser) -> None:
    for flag in ("--kv", "--mode", "--order", "--out"):
        p.add_argument(flag, required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--position", type=int, required=True)
    p.add_argument("--rc", type=int, default=0)
    p.add_argument("--mem-log")
    p.add_argument("--env", default="", help="exact env/serve args used for this sample")


def main() -> int:
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tokens")
    p.add_argument("--matched", required=True)
    p.add_argument("--work-dir")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--targets", required=True, help="'name:length ...'")
    p.set_defaults(func=cmd_tokens)
    p = sub.add_parser("ninfer-plan")
    for flag in ("--source", "--inputs", "--names", "--out-plan", "--out-map"):
        p.add_argument(flag, required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--port", type=int, default=18235)
    p.add_argument("--mode", choices=("mtp0", "mtp1", "mtp4", "fastest"), required=True)
    p.set_defaults(func=cmd_ninfer_plan)
    p = sub.add_parser("sample-ours")
    sample_args(p)
    p.add_argument("--report", required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--input-tokens", type=int, required=True)
    p.add_argument("--kind", choices=("model", "chunked"), required=True)
    p.add_argument("--expect-kv")
    p.add_argument("--expect-capacity", type=int)
    p.add_argument("--unsupported", help="reason; emits a null-metric unsupported sample")
    p.add_argument("--inputs", required=True)
    p.add_argument("--input-name", required=True)
    p.set_defaults(func=cmd_sample_ours)
    p = sub.add_parser("sample-ninfer")
    sample_args(p)
    for flag in ("--out-dir", "--request-log", "--map", "--cell-prefix"):
        p.add_argument(flag, required=True)
    p.set_defaults(func=cmd_sample_ninfer)
    p = sub.add_parser("report")
    for flag in ("--jsonl", "--out-md", "--out-json"):
        p.add_argument(flag, required=True)
    p.add_argument("--expect-cells")
    p.add_argument("--gating", help="comma list; default " + ",".join(m for m, (_, g) in METRICS.items() if g))
    p.set_defaults(func=cmd_report)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
