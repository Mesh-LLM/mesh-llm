#!/usr/bin/env python3
"""attribute_round.py PROFILE_DIR: per-family MTP4 round attribution, ours vs NInfer, 8K and 32K.
Ours: nsys report ours-round-<prompt>.nsys-rep (graphs on, --cuda-graph-trace=node), window = after the last
prompt-attention / prefill kernel of the timed request to the end; rounds from ours-round-<prompt>.json.
NInfer: ninfer-round-<prompt>.nsys-rep, kernels whose launch lies in the timed request's decode.mtp_round
NVTX ranges (those after the last 'prefill' range); rounds = number of those ranges.
Busy = union of kernel intervals; gap = window wall - busy (launch/host gaps)."""
import json, re, sqlite3, subprocess, sys
from collections import defaultdict
from pathlib import Path

FAMILIES = [
    ("draft/mtp", r"mtp|draft|native_draft|proposal|lm_head_draft|dflash"),
    ("sampling/acceptance", r"argmax|greedy|sampl|accept|topk|top_k|verify_token|commit|fold"),
    ("gdn", r"gdn|delta|recurren|conv|ssm|replay"),
    ("attention", r"attention|attn|softmax|flash|mxfp8|kv_tiled|causal|grouped_mma|kv_cache|kv_append|kv_fp8|write_fp8|paged|merge"),
    ("nvfp4 gemm", r"nvfp4|fp4|_a4_|q4"),
    ("fp8/bf16 gemm", r"fp8|e4m3|_a8_|mxf8|gemm|linear|matmul|cutlass|gemv|projection|split|bf16_k|q8"),
    ("norm/rope/elementwise", r"norm|rope|rotary|residual|add|mul|scale|silu|sigmoid|gate|cast|copy|fill|embed|memset|quantize"),
]
PREFILL = re.compile(r"attention_prompt|prefill|prompt_fp8|_prompt_")


def family(name):
    low = name.lower()
    for label, pat in FAMILIES:
        if re.search(pat, low):
            return label
    return "other"


def sqlite_of(rep):
    path = rep.with_suffix(".sqlite")
    if not path.exists():
        subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "--output", str(path), str(rep)],
                       check=True, capture_output=True)
    return sqlite3.connect(path)


def kernels(db):
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = db.execute("SELECT k.start, k.end, k.shortName, COALESCE(r.start, k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                      "LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId").fetchall()
    return [(s, e, names.get(n, "?"), l) for s, e, n, l in rows]


def union(intervals):
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    return total + ((cur_e - cur_s) if cur_e is not None else 0)


def summarize(ks, windows, rounds):
    fam, per = defaultdict(float), defaultdict(lambda: [0.0, 0])
    inside, wall = [], 0
    for ws, we in windows:
        wall += we - ws
    for s, e, n, launched in ks:
        if any(ws <= launched <= we for ws, we in windows):
            inside.append((s, e))
            fam[family(n)] += (e - s) / 1e6
            per[n][0] += (e - s) / 1e6
            per[n][1] += 1
    busy = union(inside) / 1e6
    out = {"rounds": rounds, "window_ms": wall / 1e6, "busy_ms": busy, "gap_ms": wall / 1e6 - busy,
           "per_round": {k: v / rounds for k, v in fam.items()},
           "busy_per_round": busy / rounds, "gap_per_round": (wall / 1e6 - busy) / rounds,
           "top": sorted(((n, t / rounds, c / rounds) for n, (t, c) in per.items()), key=lambda x: -x[1])[:30]}
    return out


def ours(pdir, prompt):
    db = sqlite_of(pdir / f"ours-round-{prompt}.nsys-rep")
    ks = sorted(kernels(db))
    rep = json.loads((pdir / f"ours-round-{prompt}.json").read_text())
    rounds = find_rounds(rep)
    last_prefill = max(e for s, e, n, _ in ks if PREFILL.search(n))
    end = max(e for s, e, n, _ in ks)
    # The native MTP draft prefill (bench: draft_prefill_seconds, excluded from decode) runs right after the target
    # prefill: native_mtp_q8_sliced_k_fc_c8 over the whole prompt. Skip to the first kernel after that pass so the
    # window covers rounds only, matching NInfer's window (its draft K/V are built inside the target prefill).
    draft_prefill = find_key(rep, "draft_prefill_seconds") or 0.0
    start = last_prefill
    if draft_prefill > 0:
        cutoff = last_prefill + draft_prefill * 1e9 * 0.9
        start = min((s for s, e, n, _ in ks if s >= cutoff and n.startswith("fp8_embedding_gather")), default=last_prefill)
    return summarize(ks, [(start, end)], rounds)


def find_key(obj, key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                return v
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def find_rounds(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "rounds" and isinstance(v, (int, float)) and v > 0:
                return v
            r = find_rounds(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_rounds(v)
            if r:
                return r
    return None


def ninfer(pdir, prompt):
    """NInfer dev (2c94555b) emits no decode.mtp_round ranges in serve mode: rounds are graph launches inside the
    last "generate" range. Window = end of that request's last prefill.* range to the end of generate; rounds =
    speculative.rounds from the request log's last request_done event (cross-checked with the graph-launch count)."""
    db = sqlite_of(pdir / f"ninfer-round-{prompt}.nsys-rep")
    ev = db.execute("SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)) FROM NVTX_EVENTS "
                    "WHERE (eventType = 59 OR eventType = 60) AND end IS NOT NULL").fetchall()
    windows = sorted((s, e) for s, e, t in ev if t == "decode.mtp_round")
    if windows:
        return summarize(kernels(db), windows, len(windows))
    gs, ge = max((s, e) for s, e, t in ev if t == "generate")
    # prefill.mtp_chunk also fires at request end (draft-state commit), so anchor on main-model prefill layers only.
    last_prefill = max(e for s, e, t in ev if t in ("prefill.gdn", "prefill.attention", "prefill.post_mixer")
                       and gs <= s <= ge)
    done = [json.loads(l) for l in (pdir / f"ninfer-round-{prompt}.requests.jsonl").read_text().splitlines()]
    done = [d for d in done if d.get("event") == "request_done"]
    rounds = done[-1]["speculative"]["rounds"]
    out = summarize(kernels(db), [(last_prefill, ge)], rounds)
    out["graph_launches"] = sum(1 for s, e, t in ev if t == "cuda_graph.launch" and last_prefill <= s <= ge)
    return out


def main():
    pdir = Path(sys.argv[1])
    result = {}
    for prompt in ("pg19-8k", "wiki-32k"):
        for eng, fn in (("ours", ours), ("ninfer", ninfer)):
            try:
                result[f"{eng}-{prompt}"] = fn(pdir, prompt)
            except Exception as exc:  # report, never hide
                result[f"{eng}-{prompt}"] = {"error": repr(exc)}
    (pdir / "round-attribution.json").write_text(json.dumps(result, indent=1))
    fams = [f for f, _ in FAMILIES] + ["other"]
    print("| Prompt | Family | Ours ms/round | NInfer ms/round | Delta |")
    print("|---|---|---|---|---|")
    for prompt in ("pg19-8k", "wiki-32k"):
        o, n = result[f"ours-{prompt}"], result[f"ninfer-{prompt}"]
        if "error" in o or "error" in n:
            print(f"| {prompt} | ERROR | {o.get('error', '')} | {n.get('error', '')} | |")
            continue
        for f in fams:
            a, b = o["per_round"].get(f, 0.0), n["per_round"].get(f, 0.0)
            print(f"| {prompt} | {f} | {a:.3f} | {b:.3f} | {a - b:+.3f} |")
        for label, key in (("busy (union)", "busy_per_round"), ("launch/host gap", "gap_per_round")):
            print(f"| {prompt} | {label} | {o[key]:.3f} | {n[key]:.3f} | {o[key] - n[key]:+.3f} |")
        print(f"| {prompt} | rounds | {o['rounds']} | {n['rounds']} | |")


main()
