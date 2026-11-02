#!/usr/bin/env python3
"""CPU-only attribution of existing Nsight traces; print Markdown to stdout.

Usage: python3 .omo/notes/prefill-attribution.py /tmp/prefill-attribution-20261030
The root contains ours/{bf16,fp8}.{sqlite,json}, ninfer/{bf16,fp8}.sqlite.
Databases are opened read-only. No CUDA libraries, builds, or GPU commands.
"""
from __future__ import annotations

import runpy
import sqlite3
import sys
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Kernel:
    start: int
    end: int
    name: str
    short: str
    grid_x: int
    launch: int


MAPPER = Path(__file__).resolve().parents[2] / "crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/verify-attribution.py"
BASE = runpy.run_path(str(MAPPER))


def role(k: Kernel, mtp: bool) -> str:
    """Extend the existing ordered mapper for prompt kernels and fused epilogues."""
    n = k.name.lower()
    if mtp:
        if "q8_sliced_k_fc" in n or "q8_a16_mma" in n:
            return "MTP FC"
        if "q8_projection_kv" in n or "q8_pair_gemm" in n:
            return "MTP K/V"
        return "MTP surrounding kernels"
    if "quantiz" in n:
        return "Quantize NVFP4" if "nvfp4" in n else "Quantize FP8"
    if "nvfp4" in n:
        return "NVFP4 gate/up/SwiGLU" if "swiglu" in n else "NVFP4 down/residual"
    if "fp8_a8" in n or "fp8_gemm_tail" in n:
        if "swiglu" in n:
            return "FP8 SwiGLU"
        if "reduce" in n:
            return "FP8 projection reduction"
        return "FP8 projection main"
    if "attention_prompt" in n or "kv_tiled_mma" in n or "causal_tiled_merge" in n:
        return "Attention merge" if "merge" in n else "Attention main"
    if "prepare_kernel" in n or "gdn_chunk_ninfer_prepare" in n:
        return "GDN prepare"
    if "chunk_recurrence" in n or "gdn_chunk_ninfer_recurrence" in n:
        return "GDN recurrence"
    if "causal_conv" in n:
        return "GDN convolution/history"
    if "gdn_gating" in n or "gdn_control" in n:
        return "GDN control/gating"
    if "norm" in n:
        return "Norms"
    # Reuse the decode mapper for the common norm/control cases. Prefill
    # attention preparation stays with other to reproduce the prior table.
    common = BASE["family"](k.name)
    if common == "norms":
        return "Norms"
    return "Other embedding/RoPE/KV/gate/residual"


def read_kernels(db: sqlite3.Connection) -> list[Kernel]:
    """Join CPU launch correlation, never GPU containment in CPU NVTX ranges."""
    return [Kernel(*row) for row in db.execute(
        "SELECT k.start,k.end,s.value,t.value,k.gridX,r.start "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id "
        "JOIN StringIds t ON k.shortName=t.id "
        "JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId) ORDER BY k.start"
    )]


def ranges(db: sqlite3.Connection, text: str) -> list[tuple[int, int]]:
    """Return complete named NVTX ranges."""
    return db.execute(
        "SELECT n.start,n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
        "WHERE coalesce(n.text,s.value)=? AND n.end IS NOT NULL ORDER BY n.start",
        (text,),
    ).fetchall()


def union(intervals: list[tuple[int, int]]) -> int:
    return BASE["union_ns"](intervals)


def table(header: str, rows: list[str]) -> None:
    print(header)
    print("|" + " --- |" * (header.count("|") - 1))
    print("\n".join(rows))
    print()


def compare(root: Path, kv: str) -> None:
    """Audit both windows, partition every kernel once, and print evidence."""
    selected: dict[str, list[tuple[Kernel, bool]]] = {}
    print(f"## {kv.upper()} KV\n")
    for engine in ("ours", "ninfer"):
        path = root / engine / f"{kv}.sqlite"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            ks = read_kernels(db)
            if engine == "ours":
                heads = [i for i, k in enumerate(ks) if k.short == "fp8_a16_head_mma"]
                assert len(heads) == 2, heads
                head = heads[-1]
                gathers = [i for i, k in enumerate(ks[:head])
                           if k.short == "fp8_embedding_gather" and k.grid_x == 2048]
                first = gathers[-4]
                sample_end = head + 3
                assert ks[sample_end - 1].short == "greedy_bf16_finish"
                draft_end = next(i for i in range(sample_end, len(ks))
                                 if ks[i].short == "embedding_norm_bf16" and ks[i].grid_x == 2)
                # Final target norm is included, vocabulary head and sampling
                # excluded. MTP prompt excludes the following two-row decode.
                selected[engine] = [(k, False) for k in ks[first:head]]
                selected[engine] += [(k, True) for k in ks[sample_end:draft_end]]
                print(f"Measured target GPU start `{ks[first].start}` ns, final norm end "
                      f"`{ks[head-1].end}` ns. First head `{ks[head].start}` ns, "
                      f"first sample `{ks[head+1].start}` ns, sample end `{ks[sample_end-1].end}` ns. "
                      f"Warmup head starts `{ks[heads[0]].start}` ns. "
                      "The last four 2048-row embedding gathers before the second head select "
                      "the measured four target chunks, not warmup.\n")
                print(f"MTP prompt starts `{ks[sample_end].start}` ns, ends `{ks[draft_end-1].end}` ns. "
                      f"Next kernel `{ks[draft_end].short}` has gridX=2 at `{ks[draft_end].start}` ns "
                      "and begins decode. Four FC launches have gridY=410; the following decode FC "
                      "has gridY=1. Draft prompt rows are 2048, 2048, 2048, 2046, so this capture "
                      "processes 8190 draft rows versus NInfer's 8192, a small workload mismatch.\n")
                for title, subset in [("Strict target pre-sample", ks[first:head]),
                                      ("Target head/sample tail", ks[head:sample_end]),
                                      ("MTP prompt", ks[sample_end:draft_end])]:
                    wall = subset[-1].end - subset[0].start
                    busy = union([(k.start, k.end) for k in subset])
                    print(f"- {title}: {len(subset)} calls, kernel sum "
                          f"{sum(k.end-k.start for k in subset)/1e6:.4f} ms, GPU span "
                          f"{wall/1e6:.4f} ms, non-kernel residual {(wall-busy)/1e6:.4f} ms.")
                print()
                transition = db.execute(
                    "SELECT start,end,bytes,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                    "WHERE start>=? AND start<?", (ks[sample_end-1].end, ks[sample_end].start)
                ).fetchall()
                h2d = [c for c in transition if c[3] == 1]
                print(f"The post-sample gap contains {len(h2d)} H2D copies totaling "
                      f"{sum(c[2] for c in h2d)} bytes and "
                      f"{union([(c[0],c[1]) for c in h2d])/1e6:.4f} ms copy-busy. "
                      "Runtime records show cuMemAlloc_v2, cuMemcpyHtoD_v2 and context "
                      "synchronization before draft starts. No JIT activity occurs in this gap. "
                      "It is allocation/upload overhead after greedy sampling, not evidence "
                      "of a slow draft kernel or an entirely idle GPU.\n")
                print("Largest measured inter-kernel gaps, including the target-to-draft transition:\n")
                gaps = sorted(((ks[i].start-ks[i-1].end, i) for i in range(first+1, draft_end)), reverse=True)[:5]
                table("| Gap ms | Previous kernel end ns/name | Next kernel start ns/name |", [
                    f"| {gap/1e6:.4f} | {ks[i-1].end} `{ks[i-1].short}` | {ks[i].start} `{ks[i].short}` |"
                    for gap, i in gaps])
                previous = ks[first-1].end
                copies = db.execute("SELECT start,end,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY "
                                    "WHERE start>? AND end<? AND bytes>=1048576 ORDER BY start",
                                    (previous, ks[first].start)).fetchall()
                print(f"Old session-construction zero-fill upload burst, outside prefill kernel bounds: "
                      f"{len(copies)} copies, {sum(c[2] for c in copies)} bytes, "
                      f"`{copies[0][0]}` to `{copies[-1][1]}` ns, "
                      f"{(copies[-1][1]-copies[0][0])/1e6:.4f} ms elapsed and "
                      f"{union([(c[0],c[1]) for c in copies])/1e6:.4f} ms copy-busy. "
                      "This is a host-upload schedule, not a compute kernel.\n")
            else:
                requests = ranges(db, "generate")
                assert len(requests) == 2
                start, stop = requests[-1]
                mtp = [(a,b) for a,b in ranges(db, "prefill.mtp_chunk") if start <= a < stop]
                assert len(mtp) == 4
                selected[engine] = [(k, any(a <= k.launch < b for a,b in mtp))
                                    for k in ks if start <= k.launch < mtp[-1][1]]
                chosen = [k for k, _ in selected[engine]]
                print(f"NInfer second `generate` CPU range `{start}` to `{stop}` ns; "
                      f"four MTP enqueue ends `{', '.join(str(b) for _,b in mtp)}` ns. "
                      f"GPU bounds `{chosen[0].start}` to `{chosen[-1].end}` ns. "
                      f"First/last names `{chosen[0].short}` / `{chosen[-1].short}`. "
                      "Select CPU launches through the last MTP range end, using correlationId. "
                      "Do not contain GPU timestamps in NVTX CPU enqueue spans.\n")
                after = [k for k in ks if k.launch >= mtp[-1][1]][:5]
                print("Next GPU kernels: " + "; ".join(f"`{k.short}` at {k.start} ns" for k in after) + ".\n")
                expected = {"bf16": (4405, 567.9257), "fp8": (4469, 567.1968)}[kv]
                assert len(chosen) == expected[0]
                assert abs(sum(k.end-k.start for k in chosen)/1e6-expected[1]) < 0.0001

    family: dict[str, defaultdict[str, int]] = {}
    counts: dict[str, defaultdict[str, int]] = {}
    for engine, items in selected.items():
        family[engine] = defaultdict(int)
        counts[engine] = defaultdict(int)
        for k, mtp in items:
            label = role(k, mtp)
            family[engine][label] += k.end-k.start
            counts[engine][label] += 1
        assert sum(counts[engine].values()) == len(items)
    labels = sorted(set(family['ours']) | set(family['ninfer']),
                    key=lambda n: family['ours'][n]-family['ninfer'][n], reverse=True)
    print("### Ranked family deltas\n")
    table("| Family | Ours ms | NInfer ms | Delta ms | Ours calls | NInfer calls |", [
        f"| {n} | {family['ours'][n]/1e6:.4f} | {family['ninfer'][n]/1e6:.4f} | "
        f"{(family['ours'][n]-family['ninfer'][n])/1e6:+.4f} | {counts['ours'][n]} | {counts['ninfer'][n]} |"
        for n in labels] + [f"| **Total** | **{sum(family['ours'].values())/1e6:.4f}** | "
                           f"**{sum(family['ninfer'].values())/1e6:.4f}** | "
                           f"**{(sum(family['ours'].values())-sum(family['ninfer'].values()))/1e6:+.4f}** | "
                           f"{len(selected['ours'])} | {len(selected['ninfer'])} |"])
    table("| Aligned window accounting | Ours ms | NInfer ms |", [
        f"| {label} | " + " | ".join(f"{fn(selected[e])/1e6:.4f}" for e in ('ours','ninfer')) + " |"
        for label, fn in [
            ("Kernel sum", lambda items: sum(k.end-k.start for k,_ in items)),
            ("Kernel interval union", lambda items: union([(k.start,k.end) for k,_ in items])),
            ("First-start to last-end envelope", lambda items: items[-1][0].end-items[0][0].start),
            ("Envelope minus kernel union", lambda items: items[-1][0].end-items[0][0].start-union([(k.start,k.end) for k,_ in items])),
        ]])
    print("### Top 10 individual entry deltas\n")
    print("Top 10 individually identifiable our entries, ranked by measured delta against "
          "the corresponding NInfer entry or fused entry set. Projection main, norms, "
          "control, and other contain multiple our entries with no unique one-to-one "
          "NInfer pairing, so those deltas remain in the family table rather than being "
          "arbitrarily allocated to individual kernels. NInfer paired K/V and convolution "
          "history use fused/split launch counts; they are operator-level comparisons.\n")
    def names(engine: str, label: str) -> str:
        grouped: defaultdict[str, int] = defaultdict(int)
        for k, mtp in selected[engine]:
            if role(k, mtp) == label:
                grouped[k.name if engine == 'ours' else k.short] += 1
        return '; '.join(f"`{n}` x{count}" for n,count in sorted(grouped.items()))
    table("| Our exact entries/counts | Ours ms | NInfer entries/counts | NInfer ms | Delta ms |", [
        f"| {names('ours',label)} | {family['ours'][label]/1e6:.4f} | "
        f"{names('ninfer',label)} | {family['ninfer'][label]/1e6:.4f} | "
        f"{(family['ours'][label]-family['ninfer'][label])/1e6:+.4f} |"
        for label in [n for n in labels if len({k.name for k,mtp in selected['ours']
                                              if role(k,mtp)==n}) == 1][:10]])
    print("### Individual kernel ledger\n")
    print("All exact our names and NInfer short names below carry measured time. "
          "NInfer template variants are merged only within the stated family; the script uses "
          "full demangled names to distinguish SwiGLU from other GEMMs.\n")
    ledger: defaultdict[tuple[str,str,str], list[int]] = defaultdict(lambda: [0,0])
    for engine, items in selected.items():
        for k,mtp in items:
            row = ledger[role(k,mtp),engine,k.name if engine == 'ours' else k.short]
            row[0] += 1
            row[1] += k.end-k.start
    table("| Family | Engine | Entry | Calls | Measured ms |", [
        f"| {label} | {engine} | `{name}` | {count} | {ns/1e6:.4f} |"
        for (label,engine,name),(count,ns) in sorted(ledger.items())])


def main() -> None:
    """Print both KV comparisons and fail on prior-total or window mismatches."""
    print("# Prefill kernel attribution, 8192 raw prompt tokens\n")
    print("CPU-only analysis of existing 2026-10-29 Carrack Nsight SQLite traces. "
          "All times are ms per single measured 8192-token request, not per token or round. "
          "Positive delta means ours is slower. Warmup, model loading, graph preparation, "
          "and decode are excluded. Both traces use MTP4.\n")
    print("Sources on Carrack: `/data/parity4-evidence-20261025/ours-prefill-nsys-20261029/` "
          "and `/data/parity4-evidence-20261025/ninfer-nsys-mtp4-8192-20261029/`, "
          "each with `bf16.sqlite` and `fp8.sqlite`. Our capture is pg19-8k, two output "
          "tokens, default stack, `head-bundle-a5e57a21db`, predating `a96acf789a`. "
          "NInfer pin is `2c94555b8a74c3feff25df8a50b767c22961e559`. "
          "The shared ordered mapper in `verify-attribution.py` is reused and extended "
          "for prefill names; MTP launch containment takes precedence over family rules. "
          "All intervals use trace nanoseconds. Kernel sum and interval union are both "
          "reported, so concurrent launches cannot be mistaken for wall time.\n")
    print("## Findings\n")
    print("The aligned GPU kernel deficit is 85.1584 ms BF16 and 90.2760 ms FP8, "
          "15.0% and 15.9% of NInfer kernel time. These traced kernel ratios do not "
          "reproduce or replace the separate approximately 12% cold-prefill wall claim. "
          "MTP FC plus FP8 SwiGLU account for 37.07/37.50 ms, followed by FP8 "
          "projection main at 13.68/13.18 ms. The capture actually runs NVFP4 `_tma_ldm`, "
          "not `_tma_ws`, and FP8 SwiGLU `prefill_mxf8`, not its TMA variant. "
          "Those observed entry selections settle the uncertainty in the prior note.\n")
    print("Session zero-fill is separate: the measured BF16 copy burst spans 124.7857 ms, "
          "but FP8 spans 67.8001 ms. Do not subtract a blanket 124 ms from both KVs "
          "or count those host-driven uploads as kernel time. Target chunk-boundary gaps "
          "are small, at most 0.0273 ms BF16 and 0.3005 ms FP8. The largest subsequent "
          "gap follows initial sampling and precedes draft prompt, 7.4540/4.1364 ms, "
          "and includes further allocation and H2D initialization.\n")
    print("The comparable kernel ledger includes target plus MTP prompt prefill, excluding "
          "target vocabulary head/sample. Our schedule runs draft prefill after the first "
          "target sample; NInfer interleaves draft chunks before sampling. Therefore stopping "
          "ours at first sample alone would omit its approximately 30 ms draft work. "
          "Strict target-only and head/sample totals are reported separately. The aligned "
          "our envelope includes that head/sample and the transition gap, although its "
          "kernel sum excludes them. Envelope residual is not synonymous with CPU idle.\n")
    for kv in ("bf16", "fp8"):
        compare(Path(sys.argv[1]), kv)
    print("## Reproduction and validation\n")
    print("Run with Python 3.10 or later, for example "
          "`/opt/homebrew/bin/python3.13 .omo/notes/prefill-attribution.py "
          "/tmp/prefill-attribution-20261030`. Local input directories mirror the two "
          "read-only Carrack sources as `ours/` and `ninfer/`. The script prints this "
          "report and asserts the two measured NInfer totals and call counts against "
          "the independent prior calculation in `.omo/notes/prefill-gap.md`: "
          "567.9257 ms / 4405 calls and 567.1968 ms / 4469 calls. It also asserts two "
          "requests, four measured MTP ranges and the target sample boundary. "
          "Every selected kernel is assigned exactly once. No GPU commands, builds, "
          "GPU locks, git index operations or commits were used. `kb: none`, scoped "
          "analysis deliverables only.\n")


if __name__ == "__main__":
    main()
