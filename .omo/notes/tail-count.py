#!/usr/bin/env python3
"""Count tail (2..4-row) verify rounds and split GDN QKV/Z and attention QKV time.

Usage: python3 .omo/notes/tail-count.py /tmp/verify-reattribution
Root layout: {ours,ninfer}/{bf16,fp8}.{sqlite,json} (same inputs as verify-reattribution.py).
Windows and round counts are the ones in verify-round-reattribution-20261030.md.
Read-only; no GPU.
"""
import json
import sqlite3
import statistics as st
import sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/verify-reattribution")
WINDOWS = {
    ("ours", "bf16"): (74998054677, 76773584655, 98),
    ("ours", "fp8"): (62892669629, 64417107500, 89),
    ("ninfer", "bf16"): (8217388036, 9728574903, 90),
    ("ninfer", "fp8"): (7324610769, 8683036836, 82),
}
# (role, short-name prefix, gridX)
OURS = [
    ("gdn 5-row pair qkv+z", "fp8_a16_small_t_w16s1_pair", 1024),
    ("gdn tail t2 qkv", "fp8_a16_simt_r2v16s_t2", 640),
    ("gdn tail t2 z", "fp8_a16_simt_r2v16s_t2", 384),
    ("gdn tail t4 qkv", "fp8_a16_simt_r2v16s_t4", 640),
    ("gdn tail t4 z", "fp8_a16_simt_r2v16s_t4", 384),
    ("attn 5-row q+gate", "fp8_a16_small_t_w16s1", 768),
    ("attn 5-row k+v pair", "fp8_a16_small_t_w16s1_pair", 128),
    ("attn tail t2 q+gate", "fp8_a16_simt_r2v16p_t2", 768),
    ("attn tail t2 k,v", "fp8_a16_simt_r2v16p_t2", 64),
    ("attn tail t4 q+gate", "fp8_a16_simt_r2v16s_t4", 768),
    ("attn tail t4 k,v", "fp8_a16_simt_r2v16s_t4", 64),
]
NINFER = [
    ("gdn 5-row segmented qkv+z", "fp8_a16_sliced_k_mma_kernel", 1024),
    ("attn 5-row segmented q/k/v", "fp8_a16_sliced_k_mma_kernel", 896),
]


def durations(con, lo, hi, prefix, grid):
    q = (
        "select k.end-k.start from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s "
        "on s.id=k.shortName where k.start>=? and k.end<=? and s.value like ? and k.gridX=?"
    )
    return [r[0] for r in con.execute(q, (lo, hi, prefix + "%", grid))]


for (engine, kv), (lo, hi, rounds) in WINDOWS.items():
    con = sqlite3.connect(ROOT / engine / f"{kv}.sqlite")
    print(f"== {engine} {kv}: {rounds} rounds")
    if engine == "ours":
        spec = json.load(open(ROOT / engine / f"{kv}.json"))["repetitions"][0]["speculation"]
        print(
            f"   verify_rows={spec['verify_rows']} rounds={spec['rounds']} "
            f"five_row_rounds_if_all_full={spec['verify_rows'] // 5}"
        )
    for role, prefix, grid in OURS if engine == "ours" else NINFER:
        d = durations(con, lo, hi, prefix, grid)
        if not d:
            continue
        s = sorted(d)
        print(
            f"   {role:28s} calls {len(d):5d}  mean {st.mean(d)/1e3:7.3f} us  "
            f"p10 {s[len(s)//10]/1e3:7.3f}  p90 {s[9*len(s)//10]/1e3:7.3f}  "
            f"sum/round {sum(d)/1e6/rounds:.6f} ms"
        )


def total(con, lo, hi, parts):
    return sum(sum(durations(con, lo, hi, p, g)) for p, g in parts)


print("== decomposition (ms/round; 'as-5row' = every round at the 5-row per-layer cost)")
GDN5, GDNT = [("fp8_a16_small_t_w16s1_pair", 1024)], [
    ("fp8_a16_simt_r2v16s_t2", 640), ("fp8_a16_simt_r2v16s_t2", 384),
    ("fp8_a16_simt_r2v16s_t4", 640), ("fp8_a16_simt_r2v16s_t4", 384)]
ATT5, ATTT = [("fp8_a16_small_t_w16s1", 768), ("fp8_a16_small_t_w16s1_pair", 128)], [
    ("fp8_a16_simt_r2v16p_t2", 768), ("fp8_a16_simt_r2v16p_t2", 64),
    ("fp8_a16_simt_r2v16s_t4", 768), ("fp8_a16_simt_r2v16s_t4", 64)]
for kv in ("bf16", "fp8"):
    lo, hi, r = WINDOWS[("ours", kv)]
    nlo, nhi, nr = WINDOWS[("ninfer", kv)]
    con = sqlite3.connect(ROOT / "ours" / f"{kv}.sqlite")
    ncon = sqlite3.connect(ROOT / "ninfer" / f"{kv}.sqlite")
    for role, five, tail, layers, ngrid in (("gdn qkv/z", GDN5, GDNT, 48, 1024), ("attn qkv", ATT5, ATTT, 16, 896)):
        full_calls = len(durations(con, lo, hi, *five[0]))
        full_rounds = full_calls // layers
        t5 = total(con, lo, hi, five)
        tt = total(con, lo, hi, tail)
        per_layer5 = t5 / full_calls
        tail_rounds = r - full_rounds
        actual = (t5 + tt) / 1e6 / r
        as5 = per_layer5 * layers / 1e6
        nin = sum(durations(ncon, nlo, nhi, "fp8_a16_sliced_k_mma_kernel", ngrid)) / 1e6 / nr
        print(
            f"   {kv} {role:10s} full_rounds {full_rounds} tail_rounds {tail_rounds} "
            f"5row/layer {per_layer5/1e3:.3f} us ninfer/layer {nin*1e3/layers:.3f} us | "
            f"actual {actual:.6f} as-5row {as5:.6f} ninfer {nin:.6f} | "
            f"per-call part {as5-nin:+.6f} tail part {actual-as5:+.6f} | "
            f"tail cost/request {tt/1e6:.3f} ms, same rounds at 5-row {per_layer5*layers*tail_rounds/1e6:.3f} ms"
        )
