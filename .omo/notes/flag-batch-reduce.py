#!/usr/bin/env python3
"""Reduce a flag-batch samples.tsv: per arm and cell, median of per-pair arm/base prefill and decode ratios."""
import collections, csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
by = collections.defaultdict(dict)
for r in rows:
    by[(r["kv"], r["length"], r["pair"])][r["arm"]] = r
arms = sorted({r["arm"] for r in rows} - {"base"})
cells = sorted({(k[0], k[1]) for k in by}, key=lambda c: (c[0], int(c[1])))
print("arm\tcell\tn\tprefill_median\tprefill_min\tprefill_max\tfaster_pairs\tdecode_median")
for arm in arms:
    for kv, length in cells:
        pre, dec = [], []
        for (k, l, p), d in by.items():
            if (k, l) != (kv, length) or arm not in d or "base" not in d:
                continue
            try:
                pre.append(float(d[arm]["prefill_seconds"]) / float(d["base"]["prefill_seconds"]))
                dec.append(float(d[arm]["decode_tokens_per_second"]) / float(d["base"]["decode_tokens_per_second"]))
            except (ValueError, ZeroDivisionError):
                pass
        if pre:
            print(f"{arm}\t{kv}/{length}\t{len(pre)}\t{statistics.median(pre):.4f}\t{min(pre):.4f}\t{max(pre):.4f}"
                  f"\t{sum(x < 1 for x in pre)}/{len(pre)}\t{statistics.median(dec):.4f}")
