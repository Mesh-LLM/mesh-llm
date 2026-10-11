#!/usr/bin/env python3
"""Gap budget: our runtime vs NInfer d44ab584, per op class, in milliseconds.

Modes:
  budget.py --trial DIR             build from a collect.sh trial directory
  budget.py --seed-from-summary     table from numbers already in the gap summary
  budget.py --selftest              synthetic inputs, asserts, exit 0 on pass

Rows: plain decode token per op class, verify forward (T=5) per op class,
MTP4 round split (round, verify, draft, teacher, fold, host), prefill
512/2K/8K per op class. Columns: ours ms, NInfer ms (same operation), diff ms
(ours - NInfer), cause (mapping file, else 'unexplained'), source.
Stdlib only, Python 3.9+.
"""
import argparse
import csv
import glob
import io
import json
import os
import re
import statistics
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KB = os.path.normpath(os.path.join(HERE, "..", ".."))
SUMMARY = os.path.join(KB, "findings", "ninfer-gap-summary-20261010.md")
REFBENCH = os.path.join(KB, "findings", "ninfer-reference-bench-20261009.md")
DEFAULT_SERVE = os.path.join(KB, "evidence", "combined-sweep-20261010", "sweep-ninfer-20261010")
UNEXPLAINED = "unexplained"

# Qwen3.8-27B geometry per token/row: 48 GDN + 16 attention layers; 56 NVFP4
# MLP layers and 8 FP8 MLP layers; FP8 linear+add = 48 GDN out + 16 attn out
# + 8 FP8 MLP down (matches the summary's launches/token column).
# bench family -> NInfer bench output name for (decode/verify, prefill).
BENCH = {
    "swiglu": ("swiglu_a16", "swiglu_a4"),
    "nvfp4_add": ("add_a16", "add_a4"),
    "fp8_add": ("fp8add_a16", "fp8add_a8"),
    "gdn_in": ("gdn_in_a16", "gdn_in_a8"),
    "attn_in": ("attn_in_a16", "attn_in_a8"),
    "gating": ("gating", "gating_pre"),
    "head": ("head", "head"),
    "rmsnorm": ("rmsnorm", "rmsnorm"),
}
FP8_ALL = [("gdn_in", 48), ("attn_in", 16), ("fp8_add", 72)]
# class -> (label, [(bench family, NInfer calls per token/forward/chunk or 'ours')])
CLASSES = {
    "nvfp4_swiglu": ("NVFP4 SwiGLU", [("swiglu", 56)]),
    "nvfp4_linear_add": ("NVFP4 linear+add (MLP down)", [("nvfp4_add", 56)]),
    "fp8_linear_add": ("FP8 linear+add", [("fp8_add", 72)]),
    "gdn_input_proj": ("FP8 GDN input proj (+conv)", [("gdn_in", 48)]),
    "attn_input_proj": ("FP8 attention input proj", [("attn_in", 16)]),
    "fp8_mlp_gate_up": ("FP8 MLP gate/up (no NInfer bench)", []),
    "fp8_small_t_proj": ("FP8 small-T projections (all; ours may include FP8 MLP)", FP8_ALL),
    "fp8_prefill_proj": ("FP8 A8 prefill projections (all; ours may include FP8 MLP)", FP8_ALL),
    "nvfp4_prefill_legacy": ("NVFP4 A4 prefill, legacy kernel (swiglu+add unsplit)", []),
    "lm_head": ("LM head", [("head", 1)]),
    "rmsnorm": ("RMSNorm", [("rmsnorm", "ours")]),
    "gdn_gating": ("GDN gating", [("gating", 48)]),
    "gdn_recurrence": ("GDN recurrence/chunk", []),
    "gdn_other": ("GDN conv/norm/other", []),
    "attention": ("Attention core", []),
    "quantize": ("Activation quantize", []),
    "misc": ("Misc (residual, gather, greedy, BF16)", []),
    "unclassified": ("Unclassified kernels", []),
}
# (regex on kernel name, grid[0] set or None, class). First match wins.
RULES = [
    (r"^(nvfp4_swiglu|nvfp4_a4_swiglu)", None, "nvfp4_swiglu"),
    (r"^(nvfp4_decode_exact|nvfp4_a16_small_t|nvfp4_a4_linear_add|nvfp4_linear_add)", None, "nvfp4_linear_add"),
    (r"^nvfp4_a4_prefill", None, "nvfp4_prefill_legacy"),
    (r"^fp8_a16_linear_add", None, "fp8_linear_add"),
    (r"^(fp8_a8_swiglu|fp8_swiglu)", None, "fp8_mlp_gate_up"),
    (r"^fp8_a16_gdn_conv", None, "gdn_input_proj"),
    (r"^fp8_a16_decode$", {768, 64}, "attn_input_proj"),   # N=12288 q+gate, N=1024 k/v
    (r"^fp8_a16_decode$", {1088}, "fp8_mlp_gate_up"),      # N=17408
    (r"^fp8_a16_head", None, "lm_head"),
    (r"^(fp8_a16_small_t|fp8_a16_simt|fp8_verify)", None, "fp8_small_t_proj"),
    (r"^(fp8_prefill|fp8_a8_|fp8_linear)", None, "fp8_prefill_proj"),
    (r"^(fp8_quantize|nvfp4_quantize)", None, "quantize"),
    (r"^(embedding_norm|residual_norm|rms_?norm)", None, "rmsnorm"),
    (r"^gdn_(norm_gating|gating|gates)", None, "gdn_gating"),
    (r"^gdn_(recurrent|chunk)", None, "gdn_recurrence"),
    (r"^(gdn_|causal_conv)", None, "gdn_other"),
    (r"^attention_", None, "attention"),
    (r"^(mlp_silu|residual_add|fp8_embedding|greedy|bf16_)", None, "misc"),
]
# nsys totals cover warmup + timed + partition-check passes; drop decode-only names.
DECODE_ONLY = re.compile(r"(_decode|_a16_|greedy|small_t|simt|split_decode)")


# ---------------------------------------------------------------- utilities
def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def rel(path, base):
    """Path relative to `base` if inside it, else relative to KNOWLEDGE/, else absolute."""
    path = os.path.abspath(path)
    for root, prefix in ((os.path.abspath(base), ""), (KB, "KNOWLEDGE/")):
        if path.startswith(root + os.sep):
            return prefix + os.path.relpath(path, root)
    return path


def row(label, ours, ninfer, source, kind="class", key=None, extra=None):
    diff = ours - ninfer if ours is not None and ninfer is not None else None
    return {"key": key or label, "label": label, "kind": kind, "ours_ms": ours,
            "ninfer_ms": ninfer, "diff_ms": diff, "cause": None,
            "source": source, "extra": extra or {}}


def section(sid, title, unit, rows, notes=None):
    return {"id": sid, "title": title, "unit": unit, "rows": rows, "notes": notes or []}


def add_remainder(rows):
    """Total diff minus the class diffs that have both sides."""
    total = next((r for r in rows if r["kind"] == "total"), None)
    if total is None or total["diff_ms"] is None:
        return rows
    explained = sum(r["diff_ms"] for r in rows if r["kind"] == "class" and r["diff_ms"] is not None)
    rest = row("Remainder (total diff - class diffs with both sides)", None, None,
               "computed", kind="remainder", key="remainder")
    rest["diff_ms"] = total["diff_ms"] - explained
    rows.append(rest)
    return rows


# ------------------------------------------------------------- our profiles
class Rules:
    def __init__(self, extra=None):
        self.rules = [(re.compile(p), g, c) for p, g, c in (extra or [])]
        self.rules += [(re.compile(p), g, c) for p, g, c in RULES]

    def classify(self, kernel, grid):
        g0 = grid[0] if grid else None
        for pattern, grids, cls in self.rules:
            if pattern.search(kernel) and (grids is None or g0 in grids):
                return cls
        return "unclassified"


def group_classes(kernels, rules, nsys=False):
    """kernels: list of {kernel, grid, count, total_gpu_ms} -> class -> stats."""
    out = {}
    for group in kernels:
        if nsys and DECODE_ONLY.search(group["kernel"]):
            continue
        cls = rules.classify(group["kernel"], group.get("grid"))
        slot = out.setdefault(cls, {"ms": 0.0, "count": 0, "kernels": {}})
        slot["ms"] += group["total_gpu_ms"]
        slot["count"] += group["count"]
        slot["kernels"][group["kernel"]] = slot["kernels"].get(group["kernel"], 0.0) + group["total_gpu_ms"]
    return out


def profile_kernels(doc, phase, rows=5):
    key = {"decode": "stream_decode_profile", "prefill": "stream_prefill_profile",
           "verify": "stream_verify_profile"}[phase]
    prof = doc.get(key)
    if not prof:
        return None, None
    if phase == "verify":
        fwd = prof["forwards"].get("rows%d" % rows)
        return (fwd["kernels"]["groups"], prof) if fwd else (None, prof)
    return prof["kernels"]["groups"], prof


def nsys_kernels(path):
    """nsys cuda_gpu_kern_sum CSV -> profile-like groups (ms)."""
    with open(path, newline="") as handle:
        text = handle.read()
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if "Total Time" in l and "Name" in l), None)
    if start is None:
        return []
    groups = []
    for rec in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        total = rec.get("Total Time (ns)") or rec.get("Total Time")
        name = rec.get("Name", "")
        if not total:
            continue
        groups.append({"kernel": name.split("(")[0].strip(), "grid": None,
                       "count": int(float(rec.get("Instances") or rec.get("Count") or 0)),
                       "total_gpu_ms": float(total) / 1e6})
    return groups


# ----------------------------------------------------------- NInfer benches
class NInfer:
    def __init__(self, root):
        self.root = root

    def _path(self, name, suffix):
        path = os.path.join(self.root, name + suffix)
        return path if os.path.exists(path) else None

    def median_us(self, name, t):
        """Median microseconds of bench `name` at T (or U for the head)."""
        if self.root is None:
            return None, None, t, None
        if name == "head":
            path = self._path(name, ".log")
            if not path:
                return None, None, t, None
            with open(path) as handle:
                for line in handle:
                    parts = line.strip().split(",")
                    if len(parts) > 2 and parts[0] == "fp8-full" and parts[1] == str(t):
                        return float(parts[2]), path, t, "graph"
            return None, path, t, None
        if name == "rmsnorm":
            path = self._path(name, ".log")
            if not path:
                return None, None, t, None
            best = None
            with open(path) as handle:
                for line in handle:
                    m = re.search(r"\bT=(\d+) D=5120\b.*\bmedian=([\d.]+)", line)
                    if m:
                        tt, us = int(m.group(1)), float(m.group(2))
                        if best is None or abs(tt - t) < abs(best[0] - t):
                            best = (tt, us)
            return (best[1] if best else None), path, (best[0] if best else t), "cold"
        path = self._path(name, ".csv")
        if not path:
            return None, None, t, None
        picked, cache = {}, None
        with open(path, newline="") as handle:
            for rec in csv.DictReader(handle):
                if rec.get("T") != str(t) or not rec.get("median_us"):
                    continue
                execution = rec.get("execution", "graph")
                picked[execution] = float(rec["median_us"])
                cache = rec.get("cache") or ("cold (L2 flush)" if rec.get("flush_bytes") else cache)
        value = picked.get("graph", next(iter(picked.values()), None))
        return value, path, t, cache

    def class_ms(self, cls, phase, t, our_count_per_unit, multiplier=1):
        """NInfer ms for one unit (token / forward / prompt) of class `cls`."""
        parts = CLASSES[cls][1]
        if not parts:
            return None, {"reason": "no NInfer op bench for this class"}
        total, used, missing = 0.0, [], []
        for family, calls in parts:
            name = BENCH[family][0 if phase in ("decode", "verify") else 1]
            tt = 1 if (family == "head" and phase == "prefill") else t
            us, path, used_t, cache = self.median_us(name, tt)
            if us is None:
                missing.append("%s@T=%d" % (name, tt))
                continue
            n = our_count_per_unit if calls == "ours" else calls
            total += us * n / 1000.0
            used.append({"bench": name, "T": used_t, "cache": cache, "median_us": us, "calls": n,
                         "calls_from": "our launch count" if calls == "ours" else "model geometry",
                         "file": os.path.basename(path)})
        if missing:
            return None, {"missing": missing, "used": used}
        return total * multiplier, {"used": used, "chunks": multiplier}


# ------------------------------------------------------------ trial builder
def op_section(sid, title, unit, groups, divisor, ninfer, warm, phase, t, chunks, source, total=None):
    rows = []
    classes = group_classes(groups, RULES_ACTIVE, nsys=source.endswith(".csv"))
    for cls, stats in classes.items():
        ours = stats["ms"] / divisor
        per_unit = stats["count"] / divisor / chunks
        nin, detail = ninfer.class_ms(cls, phase, t, per_unit, chunks)
        nin_w, _ = warm.class_ms(cls, phase, t, per_unit, chunks)
        extra = {"launches_per_unit": stats["count"] / divisor, "ninfer": detail,
                 "ninfer_other_pass_ms": nin_w,
                 "top_kernels": sorted(stats["kernels"].items(), key=lambda kv: -kv[1])[:4]}
        rows.append(row(CLASSES[cls][0], ours, nin, source, key=cls, extra=extra))
    if total is not None:
        rows.insert(0, total)
    return section(sid, title, unit, add_remainder(rows))


def serve_trials(serve, mode, prompt):
    files = sorted(glob.glob(os.path.join(serve, mode, "trial-%s-r*.json" % prompt)))
    return [load_json(f)["observation"]["timings"] for f in files], files


def serve_mtp(serve, prompt_tokens):
    path = os.path.join(serve, "mtp4-fp8-requests.jsonl")
    if not os.path.exists(path):
        return None, path
    rounds, host = [], []
    with open(path) as handle:
        for line in handle:
            rec = json.loads(line)
            spec = rec.get("speculative")
            if not spec or rec.get("result", {}).get("prompt_tokens") != prompt_tokens:
                continue
            n = spec["rounds"]
            rounds.append(rec["timings_seconds"]["decode"] * 1000.0 / n)
            host.append(rec["engine_timing"]["host_exposed_seconds"]["total"] * 1000.0 / n)
    return {"round": median(rounds), "host": median(host), "requests": len(rounds)}, path


def build_from_trial(trial, serve, ninfer_pass, prompt):
    ours = os.path.join(trial, "ours")
    other = "warm" if ninfer_pass == "cold" else "cold"
    nin = NInfer(os.path.join(trial, "ninfer", ninfer_pass))
    nin_other = NInfer(os.path.join(trial, "ninfer", other))
    if serve is None:
        serve = os.path.join(trial, "ninfer-serve") if os.path.isdir(os.path.join(trial, "ninfer-serve")) else DEFAULT_SERVE
    sections = []

    def opt(path):
        return load_json(path) if os.path.exists(path) else None

    def mtp0(p):
        timings, files = serve_trials(serve, "mtp0-bf16", p)
        return timings, (rel(files[0], trial) if files else "missing %s/mtp0-bf16" % serve)

    # Plain decode token.
    timed = opt(os.path.join(ours, "timed-%s.json" % prompt))
    dec_timings, dec_src = mtp0(prompt)
    ours_tok = median([1000.0 / r["decode_tokens_per_second"] for r in (timed or {}).get("repetitions", [])])
    total = row("Whole token (timed, graph on)", ours_tok,
                median([t["predicted_per_token_ms"] for t in dec_timings]),
                "ours/timed-%s.json decode_tokens_per_second; %s predicted_per_token_ms" % (prompt, dec_src),
                kind="total", key="total")
    doc = opt(os.path.join(ours, "prof-decode-%s.json" % prompt))
    if doc:
        groups, prof = profile_kernels(doc, "decode")
        sections.append(op_section("decode", "Plain decode token (%s, BF16 KV)" % prompt, "ms/token",
                                   groups, prof["decode_tokens"], nin, nin_other, "decode", 1, 1,
                                   "ours/prof-decode-%s.json" % prompt, total))
    # Verify forward, 5 rows.
    doc = opt(os.path.join(ours, "prof-verify-%s.json" % prompt))
    if doc:
        groups, _ = profile_kernels(doc, "verify", 5)
        if groups:
            sections.append(op_section("verify5", "Verify forward, 5 rows (%s, eager)" % prompt, "ms/forward",
                                       groups, 1, nin, nin_other, "verify", 5, 1,
                                       "ours/prof-verify-%s.json rows5" % prompt))
    # MTP4 round split.
    mtp = opt(os.path.join(ours, "mtp4-%s.json" % prompt))
    nmtp, nsrc = serve_mtp(serve, 512 if prompt == "pg19-512" else -1)
    if mtp:
        reps = [r for r in mtp.get("repetitions", []) if "speculation" in r]
        def per_round(fn):
            return median([fn(r) * 1000.0 / r["speculation"]["rounds"] for r in reps])
        phases = ["verify", "draft", "teacher", "fold"]
        src = "ours/mtp4-%s.json repetitions[].speculation.phase_seconds" % prompt
        rows = [row("Round total", per_round(lambda r: r["decode_total_seconds"]),
                    nmtp and nmtp["round"], "%s decode_total_seconds/rounds; %s timings_seconds.decode/rounds" % (src, rel(nsrc, trial)),
                    kind="total", key="round")]
        for ph in phases:
            rows.append(row(ph.capitalize(), per_round(lambda r, ph=ph: r["speculation"]["phase_seconds"][ph]),
                            None, src, key=ph, extra={"ninfer": "no per-phase split (mtp_round bench failed 2026-10-09)"}))
        rows.append(row("Host / unattributed", per_round(lambda r: r["decode_total_seconds"] - sum(r["speculation"]["phase_seconds"][p] for p in phases)),
                        nmtp and nmtp["host"], "%s decode_total - phases; NInfer engine_timing.host_exposed_seconds.total/rounds" % src, key="host"))
        acc = median([r["speculation"]["acceptance_rate"] for r in reps])
        sections.append(section("mtp4", "MTP4 round split (%s; NInfer FP8 KV, ours BF16 KV)" % prompt, "ms/round",
                                add_remainder(rows), ["our acceptance %.3f" % acc if acc is not None else "acceptance n/a"]))
    # Prefill sections.
    plan = [("prefill512", "pg19-512", 512, 1), ("prefill2k", "wiki-2k", 2048, 1), ("prefill8k", "pg19-8k", 2048, 4)]
    for sid, p, t, chunks in plan:
        timings, src = mtp0(p)
        if p == "pg19-512":
            tdoc = timed
            ours_ms = median([512000.0 / r["prefill_input_tokens_per_second"] for r in (tdoc or {}).get("repetitions", [])])
            osrc = "ours/timed-pg19-512.json prefill_input_tokens_per_second"
        else:
            cdoc = opt(os.path.join(ours, "chunk-%s.json" % p))
            ours_ms = median([r["prefill_sum_seconds"] * 1000.0 for r in (cdoc or {}).get("repetitions", [])])
            osrc = "ours/chunk-%s.json prefill_sum_seconds" % p
        total = row("Whole prefill (timed)", ours_ms, median([t_["prompt_ms"] for t_ in timings]),
                    "%s; %s prompt_ms" % (osrc, src), kind="total", key="total")
        groups, source, divisor, scale, notes = None, None, 1, 1, []
        nsys = (sorted(glob.glob(os.path.join(ours, "nsys-prefill-%s_*kern*sum*.csv" % p))) or [""])[0]
        if p != "pg19-512" and nsys:
            groups, source = nsys_kernels(nsys), rel(nsys, trial)
            divisor = NSYS_PASSES.get(p, 1)
            notes.append("nsys totals divided by %d prefill passes (warmup, timed, partition check)" % divisor)
        else:
            for name, k in (("prof-prefill-%s.json" % p, 1), ("prof-prefill-%s-first2k.json" % p, chunks)):
                d = opt(os.path.join(ours, name))
                g = d and profile_kernels(d, "prefill")[0]
                if d and not g:
                    notes.append("ours/%s has no stream_prefill_profile (completed=%s)" % (name, d.get("completed")))
                if g:
                    groups, source, scale = g, "ours/" + name, k
                    if k > 1:
                        notes.append("first 2048 rows x%d: underestimates attention at later chunks" % k)
                    break
        if groups is None:
            sections.append(section(sid, "Prefill %s" % p, "ms/prompt", [total], notes + ["no kernel profile found"]))
            continue
        groups = [dict(g, total_gpu_ms=g["total_gpu_ms"] * scale, count=g["count"] * scale) for g in groups]
        sec = op_section(sid, "Prefill %s (%d-row chunks x%d)" % (p, t, chunks), "ms/prompt", groups, divisor,
                         nin, nin_other, "prefill", t, chunks, source, total)
        sec["notes"] += notes
        sections.append(sec)
    return {"mode": "trial", "trial": trial, "ninfer_pass": ninfer_pass, "serve": serve, "sections": sections}


# ------------------------------------------------------------- summary seed
S = "findings/ninfer-gap-summary-20261010.md"
RB = "findings/ninfer-reference-bench-20261009.md"
# (file, line, snippet that must appear on that line)
def cite(file, line, snippet):
    return {"file": file, "line": line, "snippet": snippet}


def seed_sections():
    def dec(label, key, ours_us, nin_us, n, line, snip):
        return row(label, ours_us * n / 1000.0, nin_us * n / 1000.0,
                   "%s:%d (%s us vs %s us x %d launches/token)" % (S, line, ours_us, nin_us, n), key=key,
                   extra={"cite": [cite(S, line, snip)]})
    decode = [
        row("Whole token (timed, graph on)", 1000 / 62.93, 1000 / 77.1, "%s:126 (62.93 vs 77.1 tok/s)" % S,
            kind="total", key="total", extra={"cite": [cite(S, 126, "63.06 / 62.93 | 77.1 / 77.1")]}),
        dec("NVFP4 SwiGLU", "nvfp4_swiglu", 79, 65, 56, 40, "| NVFP4 SwiGLU A16 | 79 us | 65 us | 56 |"),
        dec("FP8 GDN input proj (+conv)", "gdn_input_proj", 65, 53, 48, 41, "| FP8 GDN input + conv | 65 us | 53 us | 48 |"),
        dec("FP8 linear+add", "fp8_linear_add", 27.8, 22.5, 72, 42, "| FP8 linear+add A16 | 27.8 us | 22.5 us | 72 |"),
        dec("NVFP4 linear+add (MLP down)", "nvfp4_linear_add", 34.8, 36.5, 56, 43, "| NVFP4 linear+add A16 | 34.8 us | 36.5 us | 56 |"),
    ]
    rounds = 81
    ours_round = 256 / 115.8 / rounds * 1000
    mtp = [
        row("Round total", ours_round, 16.08,
            "%s:127 (115.8 tok/s, 256 tok, 81 rounds); NInfer %s:17 (16.08 ms/round)" % (S, RB), kind="total", key="round",
            extra={"cite": [cite(S, 127, "115.8 (acc 0.545)"), cite(S, 75, "over 81 rounds"), cite(RB, 17, "16.08")]}),
        row("Verify", 21.0, None, "%s:132 (verify ~21 ms)" % S, key="verify",
            extra={"cite": [cite(S, 132, "verify ~21 ms")]}),
        row("Draft", 267.0 / rounds, None, "%s:75 (draft 0.267 s / 81 rounds)" % S, key="draft",
            extra={"cite": [cite(S, 75, "0.267 s")]}),
        row("Teacher", 252.0 / rounds, None, "%s:75 (teacher 0.252 s / 81 rounds)" % S, key="teacher",
            extra={"cite": [cite(S, 75, "teacher 0.252 s")]}),
        row("Fold", None, None, "not in gap summary; collect.sh measures it", key="fold"),
        row("Host / unattributed", None, None, "not in gap summary; collect.sh measures it", key="host"),
    ]
    p512 = [
        row("Whole prefill (timed)", 512000 / 8372, 512000 / 10599, "%s:123 (8,372 vs 10,593-10,605 tok/s, midpoint)" % S,
            kind="total", key="total", extra={"cite": [cite(S, 123, "| Prefill pg19-512 | 8,372 | 10,593-10,605 |")]}),
        row("NVFP4 SwiGLU", 266 * 56 / 1000, 168 * 56 / 1000, "%s:52-53 (266 vs 168 us at T512 x 56 layers)" % S,
            key="nvfp4_swiglu", extra={"cite": [cite(S, 52, "SwiGLU 266 us"), cite(S, 53, "vs 168 us at T512")]}),
        row("Activation quantize (FP8)", 1.66, None, "%s:88 (fp8 quantize 1.66 ms per pg19-512 prefill)" % S,
            key="quantize", extra={"cite": [cite(S, 88, "4.4 -> 1.66 ms per pg19-512 prefill")]}),
    ]
    p2k = [row("Whole prefill (timed)", 2048000 / 9506.5, 2048000 / 15172.5,
               "%s:124 (9,504-9,509 vs 15,147-15,198 tok/s, midpoints)" % S, kind="total", key="total",
               extra={"cite": [cite(S, 124, "| Prefill wiki-2k (2048 chunks) | 9,504-9,509 | 15,147-15,198 |")]})]
    p8k = [row("Whole prefill (timed)", 8192000 / 8671, 8192000 / 14397,
               "%s:125 (8,670-8,672 vs 14,394-14,400 tok/s, midpoints)" % S, kind="total", key="total",
               extra={"cite": [cite(S, 125, "| Prefill pg19-8k (2048 chunks) | 8,670-8,672 | 14,394-14,400 |")]})]
    per_launch = "per-launch op-bench numbers scaled by launches/token; NInfer cold-cache op benches"
    return [
        section("decode", "Plain decode token (pg19-512, BF16 KV)", "ms/token", add_remainder(decode),
                [per_launch, "summary line 45 says these four explain ~2.3 ms of the 3.0 ms gap; the per-launch table itself gives the smaller class diffs shown, so the remainder is an upper bound"]),
        section("mtp4", "MTP4 round split (pg19-512; NInfer FP8 KV, ours BF16 KV)", "ms/round", add_remainder(mtp),
                ["NInfer per-phase split unavailable (round bench exited 1), so the remainder is the whole round diff",
                 "our phases are rounded summary figures (verify ~21 ms) and can exceed the round total",
                 "summary also gives verify 19.2 ms (line 30) before Batch D"]),
        section("prefill512", "Prefill pg19-512", "ms/prompt", add_remainder(p512),
                ["per-op prefill numbers in the summary exist only for SwiGLU and FP8 quantize"]),
        section("prefill2k", "Prefill wiki-2k (2048-row chunks)", "ms/prompt", p2k,
                ["summary gives only a ~1.6x per-launch ratio at 2K-8K (line 134-135), no per-op ms"]),
        section("prefill8k", "Prefill pg19-8k (2048-row chunks x4)", "ms/prompt", p8k, []),
    ]


SEED_CAUSES = {
    "decode:nvfp4_swiglu": "per-launch kernel gap; native M128x4 scale layout did not move it (summary 95-99); NInfer interleaved gate/up rows not ported (47-49)",
    "decode:gdn_input_proj": "same schedule/arithmetic as NInfer; static-K, plain loads, prefetch did not help (summary 46-48)",
    "decode:fp8_linear_add": "same schedule/arithmetic as NInfer; static-K, plain loads, prefetch did not help (summary 46-48)",
    "mtp4:verify": "NVFP4 small-T kernels near NInfer T=5; FP8 small-T projections, per-row norms, 942 launches (summary 32-34)",
    "mtp4:draft": "default-stream draft, per-op cuMemAlloc/cuMemFree and syncs; not in stream graph (summary 74-80, 91-93)",
    "mtp4:teacher": "host-synchronized teacher forward (summary 31-32, 74-75)",
    "prefill512:nvfp4_swiglu": "no producer warp/setmaxnreg (250-255 regs), no swizzled scales + ldmatrix (summary 53-57)",
    "prefill512:quantize": "unfused RMSNorm + FP8 quantize; fusion measured -0.4% (summary 85-89, 106)",
    "prefill2k:total": "prefill kernels ~1.6x NInfer per launch at 2K-8K chunks (summary 134-135)",
    "prefill8k:total": "prefill kernels ~1.6x NInfer per launch at 2K-8K chunks (summary 134-135)",
}


def check_citations(sections, root=KB):
    problems = []
    cache = {}
    for sec in sections:
        for r in sec["rows"]:
            for c in r["extra"].get("cite", []):
                path = os.path.join(root, c["file"])
                if path not in cache:
                    cache[path] = open(path).read().splitlines() if os.path.exists(path) else None
                lines = cache[path]
                if lines is None:
                    problems.append("%s missing" % c["file"])
                elif not (0 < c["line"] <= len(lines)) or c["snippet"] not in lines[c["line"] - 1]:
                    problems.append("%s:%d does not contain %r" % (c["file"], c["line"], c["snippet"]))
    return problems


# ----------------------------------------------------------------- output
def apply_causes(budget, causes):
    for sec in budget["sections"]:
        for r in sec["rows"]:
            r["cause"] = causes.get("%s:%s" % (sec["id"], r["key"])) or causes.get(r["key"]) or UNEXPLAINED


def sort_rows(budget):
    order = {"total": 0, "class": 1, "remainder": 2}
    for sec in budget["sections"]:
        sec["rows"].sort(key=lambda r: (order[r["kind"]], r["diff_ms"] is None,
                                        -(r["diff_ms"] or 0.0), -(r["ours_ms"] or 0.0)))


def fmt(value):
    return "n/a" if value is None else "%.3f" % value


def render_md(budget):
    out = ["# Gap budget vs NInfer d44ab584", "",
           "Qwen3.8-27B NVFP4, RTX 5090 (Carrack GPU0). Mode: `%s`." % budget["mode"],
           "Diff = ours - NInfer; rows sorted by diff within each section.", ""]
    if budget["mode"] == "trial":
        out += ["Trial `%s`, NInfer op-bench pass `%s`, serve evidence `%s`." % (
            budget["trial"], budget["ninfer_pass"], budget["serve"]), ""]
    for sec in budget["sections"]:
        out += ["## %s (%s)" % (sec["title"], sec["unit"]), "",
                "| Row | Ours ms | NInfer ms | Diff ms | Cause | Source |", "| --- | ---: | ---: | ---: | --- | --- |"]
        for r in sec["rows"]:
            label = "**%s**" % r["label"] if r["kind"] == "total" else r["label"]
            out.append("| %s | %s | %s | %s | %s | %s |" % (label, fmt(r["ours_ms"]), fmt(r["ninfer_ms"]),
                                                          fmt(r["diff_ms"]), r["cause"].replace("|", "/"),
                                                          r["source"].replace("|", "/")))
        out += [""] + ["- %s" % n for n in sec["notes"]] + ([""] if sec["notes"] else [])
    if budget.get("citation_problems"):
        out += ["## Citation problems", ""] + ["- %s" % p for p in budget["citation_problems"]] + [""]
    return "\n".join(out)


def load_mapping(path):
    if not path:
        return {}, []
    data = load_json(path)
    rules = [(r["pattern"], set(r["grid0"]) if r.get("grid0") else None, r["class"]) for r in data.get("rules", [])]
    for r in rules:
        if r[2] not in CLASSES:
            raise SystemExit("mapping rule class %r not in %s" % (r[2], sorted(CLASSES)))
    return data.get("causes", {}), rules


RULES_ACTIVE = Rules()
NSYS_PASSES = {"wiki-2k": 4, "pg19-8k": 2}


def emit(budget, args):
    md = render_md(budget)
    if args.out_md:
        with open(args.out_md, "w") as handle:
            handle.write(md + "\n")
    if args.out_json:
        with open(args.out_json, "w") as handle:
            json.dump(budget, handle, indent=2)
    if not args.out_md:
        print(md)


# --------------------------------------------------------------- selftest
def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)


def _groups(*items):
    return {"groups": [{"kernel": k, "grid": [g, 1, 1], "block": [256, 1, 1], "count": c,
                        "total_gpu_ms": ms, "min_gpu_ms": 0, "max_gpu_ms": 0, "dynamic_shared_bytes": 0}
                       for k, g, c, ms in items], "launch_count": 0, "total_gpu_ms": 0}


def selftest():
    global RULES_ACTIVE
    tmp = tempfile.mkdtemp(prefix="gapbudget-")
    t = os.path.join(tmp, "trial")
    ours = os.path.join(t, "ours")
    lin = "op,policy,T,median_us\n"
    for d, scale in (("cold", 1.0), ("warm", 0.5)):
        nd = os.path.join(t, "ninfer", d)
        _write(os.path.join(nd, "swiglu_a16.csv"), lin + "x,A16,1,%f\nx,A16,5,%f\n" % (65 * scale, 66 * scale))
        _write(os.path.join(nd, "swiglu_a4.csv"), lin + "x,A4,512,%f\nx,A4,2048,%f\n" % (168 * scale, 544 * scale))
        _write(os.path.join(nd, "fp8add_a16.csv"), lin + "x,A16,1,22.5\n")
        _write(os.path.join(nd, "gating.csv"), "T,execution,median_us\n1,eager,4.4\n1,graph,3.6\n")
        _write(os.path.join(nd, "head.log"), "profile,U,median_us\nq8-full,1,825\nfp8-full,1,770.0\nfp8-full,5,771.0\n")
        _write(os.path.join(nd, "rmsnorm.log"), "dflash2_hidden T=1 D=5120 H=1 median=4.0 us\n"
                                                "dflash2_hidden T=2048 D=5120 H=1 median=16.0 us\n")
    dec = _groups(("nvfp4_swiglu_a16_act", 2176, 448, 35.84), ("fp8_a16_linear_add_decode", 320, 576, 16.128),
                  ("fp8_a16_decode", 1088, 128, 8.0), ("embedding_norm_bf16", 1, 656, 8.0),
                  ("fp8_a16_head_mma", 15520, 8, 6.4), ("gdn_norm_gating_ninfer", 48, 384, 1.6),
                  ("mystery_kernel", 1, 8, 0.8))
    _write(os.path.join(ours, "prof-decode-pg19-512.json"), json.dumps(
        {"stream_decode_profile": {"phase": "decode", "decode_tokens": 8, "kernels": dec}}))
    ver = _groups(("nvfp4_swiglu_small_t_w8s2", 1, 56, 3.92), ("fp8_a16_head_mma", 1, 5, 3.77),
                  ("fp8_a16_small_t_w16s1", 1, 48, 1.7))
    _write(os.path.join(ours, "prof-verify-pg19-512.json"), json.dumps(
        {"stream_verify_profile": {"phase": "verify", "forwards": {"rows5": {"kernels": ver}}}}))
    pre = _groups(("nvfp4_a4_swiglu_prefill_tma", 1, 56, 14.896), ("fp8_quantize_bf16", 1, 224, 1.66))
    for p in ("pg19-512", "wiki-2k"):
        _write(os.path.join(ours, "prof-prefill-%s.json" % p), json.dumps({"stream_prefill_profile": {"kernels": pre}}))
    _write(os.path.join(ours, "prof-prefill-pg19-8k-first2k.json"), json.dumps({"stream_prefill_profile": {"kernels": pre}}))
    _write(os.path.join(ours, "timed-pg19-512.json"), json.dumps({"repetitions": [
        {"decode_tokens_per_second": 62.5, "prefill_input_tokens_per_second": 8000.0},
        {"decode_tokens_per_second": 62.5, "prefill_input_tokens_per_second": 8000.0}]}))
    _write(os.path.join(ours, "chunk-wiki-2k.json"), json.dumps({"repetitions": [{"prefill_sum_seconds": 0.2}]}))
    _write(os.path.join(ours, "nsys-prefill-pg19-8k_cuda_gpu_kern_sum.csv"),
           "Time (%),Total Time (ns),Instances,Avg (ns),Name\n90,8000000,448,1,nvfp4_a4_swiglu_prefill_tma\n"
           "10,4000000,8,1,nvfp4_swiglu_a16_act\n")
    ph = {"verify": 1.62, "draft": 0.27, "teacher": 0.27, "fold": 0.0081}
    _write(os.path.join(ours, "mtp4-pg19-512.json"), json.dumps({"repetitions": [
        {"decode_total_seconds": 2.43, "speculation": {"rounds": 81, "acceptance_rate": 0.545, "phase_seconds": ph}}]}))
    serve = os.path.join(tmp, "serve")
    for p, pm, ppt in (("pg19-512", 50.0, 13.0), ("wiki-2k", 135.0, 13.1)):
        _write(os.path.join(serve, "mtp0-bf16", "trial-%s-r1.json" % p),
               json.dumps({"observation": {"timings": {"prompt_ms": pm, "predicted_per_token_ms": ppt}}}))
    _write(os.path.join(serve, "mtp4-fp8-requests.jsonl"), json.dumps({"event": "x"}) + "\n" + json.dumps({
        "speculative": {"rounds": 81}, "result": {"prompt_tokens": 512},
        "timings_seconds": {"decode": 1.296}, "engine_timing": {"host_exposed_seconds": {"total": 0.0162}}}) + "\n")
    causes = {"decode:nvfp4_swiglu": "layout", "verify": "verify cause"}
    RULES_ACTIVE = Rules([(r"^mystery_", None, "misc")])
    b = build_from_trial(t, serve, "cold", "pg19-512")
    apply_causes(b, causes)
    sort_rows(b)
    sec = {s["id"]: s for s in b["sections"]}
    rows = {s: {r["key"]: r for r in sec[s]["rows"]} for s in sec}
    close = lambda a, e: a is not None and abs(a - e) < 1e-6
    d = rows["decode"]
    assert close(d["nvfp4_swiglu"]["ours_ms"], 4.48), d["nvfp4_swiglu"]
    assert close(d["nvfp4_swiglu"]["ninfer_ms"], 65 * 56 / 1000.0)
    assert close(d["nvfp4_swiglu"]["extra"]["ninfer_other_pass_ms"], 32.5 * 56 / 1000.0)
    assert d["nvfp4_swiglu"]["cause"] == "layout"
    assert close(d["fp8_linear_add"]["ninfer_ms"], 22.5 * 72 / 1000.0)
    assert d["fp8_mlp_gate_up"]["ninfer_ms"] is None and d["fp8_mlp_gate_up"]["cause"] == UNEXPLAINED
    assert close(d["rmsnorm"]["ninfer_ms"], 4.0 * 82 / 1000.0)            # 656/8 launches
    assert close(d["lm_head"]["ninfer_ms"], 0.770)
    assert close(d["gdn_gating"]["ninfer_ms"], 3.6 * 48 / 1000.0)         # graph row preferred
    assert "misc" in d and "unclassified" not in d                       # mapping rule applied
    assert close(d["total"]["ours_ms"], 16.0) and close(d["total"]["ninfer_ms"], 13.0)
    explained = sum(r["diff_ms"] for r in sec["decode"]["rows"] if r["kind"] == "class" and r["diff_ms"] is not None)
    assert close(d["remainder"]["diff_ms"], 3.0 - explained)
    diffs = [r["diff_ms"] for r in sec["decode"]["rows"] if r["kind"] == "class" and r["diff_ms"] is not None]
    assert diffs == sorted(diffs, reverse=True) and sec["decode"]["rows"][0]["kind"] == "total"
    v = rows["verify5"]
    assert close(v["nvfp4_swiglu"]["ninfer_ms"], 66 * 56 / 1000.0)
    assert close(v["lm_head"]["ninfer_ms"], 0.771)
    assert v["fp8_small_t_proj"]["ninfer_ms"] is None                    # gdn_in/attn_in missing
    assert v["fp8_small_t_proj"]["extra"]["ninfer"]["missing"]
    m = rows["mtp4"]
    assert close(m["round"]["ours_ms"], 30.0) and close(m["round"]["ninfer_ms"], 16.0)
    assert close(m["verify"]["ours_ms"], 20.0) and m["verify"]["ninfer_ms"] is None
    assert close(m["host"]["ours_ms"], (2.43 - sum(ph.values())) * 1000 / 81)
    assert close(m["host"]["ninfer_ms"], 0.2)
    p = rows["prefill512"]
    assert close(p["total"]["ours_ms"], 64.0) and close(p["total"]["ninfer_ms"], 50.0)
    assert close(p["nvfp4_swiglu"]["ninfer_ms"], 168 * 56 / 1000.0)
    p2 = rows["prefill2k"]
    assert close(p2["total"]["ours_ms"], 200.0) and close(p2["nvfp4_swiglu"]["ninfer_ms"], 544 * 56 / 1000.0)
    p8 = rows["prefill8k"]
    assert close(p8["nvfp4_swiglu"]["ours_ms"], 4.0)                      # 8 ms nsys / 2 passes, decode name dropped
    assert close(p8["nvfp4_swiglu"]["ninfer_ms"], 544 * 56 * 4 / 1000.0)  # 4 chunks of T=2048
    assert p8["total"]["ours_ms"] is None
    md = render_md(b)
    assert "| **Whole token (timed, graph on)** | 16.000 | 13.000 | 3.000 |" in md, md
    json.dumps(b)
    # Seed mode: citations must resolve against the real knowledge files.
    s = {"mode": "seed", "sections": seed_sections()}
    problems = check_citations(s["sections"])
    assert not problems, problems
    apply_causes(s, SEED_CAUSES)
    sort_rows(s)
    sd = {r["key"]: r for r in s["sections"][0]["rows"]}
    assert close(sd["nvfp4_swiglu"]["diff_ms"], 14 * 56 / 1000.0)
    assert sd["nvfp4_linear_add"]["diff_ms"] < 0
    # Fake citation detection.
    bad = [section("x", "x", "ms", [row("r", 1, 1, "s", extra={"cite": [cite(S, 1, "not there")]})])]
    assert check_citations(bad)
    RULES_ACTIVE = Rules()
    print("selftest: ok (%s)" % tmp)
    return 0


def main(argv=None):
    global RULES_ACTIVE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", help="collect.sh trial directory (contains ours/ and ninfer/)")
    mode.add_argument("--seed-from-summary", action="store_true")
    mode.add_argument("--selftest", action="store_true")
    ap.add_argument("--ninfer-serve", help="run-ninfer-rebase.sh output dir (default: <trial>/ninfer-serve or combined-sweep-20261010)")
    ap.add_argument("--ninfer-pass", choices=["cold", "warm"], default="cold")
    ap.add_argument("--prompt", default="pg19-512", help="prompt for decode/verify/MTP rows")
    ap.add_argument("--mapping", help="JSON: {\"causes\": {\"section:key\"|\"key\": text}, \"rules\": [...]}")
    ap.add_argument("--nsys-passes", default="wiki-2k=4,pg19-8k=2",
                    help="prefill passes inside each nsys capture (warmup + timed + partition check)")
    ap.add_argument("--out-md")
    ap.add_argument("--out-json")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    causes, rules = load_mapping(args.mapping)
    RULES_ACTIVE = Rules(rules)
    for item in args.nsys_passes.split(","):
        key, _, value = item.partition("=")
        NSYS_PASSES[key] = int(value)
    if args.seed_from_summary:
        budget = {"mode": "seed-from-summary", "sections": seed_sections()}
        budget["citation_problems"] = check_citations(budget["sections"])
        merged = dict(SEED_CAUSES)
        merged.update(causes)
        apply_causes(budget, merged)
    else:
        budget = build_from_trial(os.path.abspath(args.trial), args.ninfer_serve, args.ninfer_pass, args.prompt)
        apply_causes(budget, causes)
    sort_rows(budget)
    emit(budget, args)
    return 1 if budget.get("citation_problems") else 0


if __name__ == "__main__":
    sys.exit(main())
