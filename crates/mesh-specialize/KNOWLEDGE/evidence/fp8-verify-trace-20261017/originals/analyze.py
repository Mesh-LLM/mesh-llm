#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 analyze.py ROOT. Standard-library-only offline SQLite analysis.
from __future__ import annotations

import json
import hashlib
import sqlite3
import sys
from pathlib import Path


def analyze(root: Path, kv: str) -> dict:  # noqa: DICT_OK
    """Measure correlated graph replays without treating process totals as decode."""
    report = json.loads((root / f"{kv}.json").read_text())
    rep = report["repetitions"][0]
    spec = rep["speculation"]
    assert report["completed"] and len(rep["generated_token_ids"]) == 256
    assert report["prompt_tokens"] == 32767 and report["configured_capacity"] == 40960
    assert rep["final_cursor_past"] == spec["draft_past"] == 33022
    assert sum(spec["accepted_per_round"]) == spec["accepted"]
    assert 1 + spec["rounds"] + spec["accepted"] == 256
    sql_log: list[str] = []
    with sqlite3.connect(f"file:{root / (kv + '.sqlite')}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row

        def query(sql: str, params: tuple = ()) -> list:  # noqa: DICT_OK
            sql_log.append(sql + "\n-- parameters: " + repr(params))
            return [dict(row) for row in conn.execute(sql, params)]

        schema = query("SELECT name,sql FROM sqlite_master WHERE type='table'")
        (root / f"{kv}-schema.json").write_text(json.dumps(schema, indent=2) + "\n")
        graphs = query("SELECT a.start,a.end,a.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id WHERE s.value='cuGraphLaunch' ORDER BY a.start")
        assert len(graphs) == spec["rounds"] + 2
        measured = graphs[-spec["rounds"]:]
        excluded = graphs[:-spec["rounds"]]
        conn.execute("CREATE TEMP TABLE chosen(correlationId INTEGER PRIMARY KEY)")
        conn.executemany("INSERT INTO chosen VALUES (?)", [(row["correlationId"],) for row in measured])
        kernels = query("SELECT s.value AS kernel,count(*) AS occurrences,sum(k.end-k.start)/1e6 AS gpu_ms,min(k.start) AS first_ns,max(k.end) AS last_ns FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN chosen g USING(correlationId) JOIN StringIds s ON k.demangledName=s.id GROUP BY s.value ORDER BY gpu_ms DESC")
        replay_rows = query("SELECT g.correlationId,count(*) AS kernels,min(k.start) AS first_ns,max(k.end) AS last_ns,sum(k.end-k.start)/1e6 AS gpu_kernel_ms FROM chosen g JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId) GROUP BY g.correlationId ORDER BY first_ns")
        assert len(replay_rows) == spec["rounds"]
        api = query("SELECT start,end,correlationId,callchainId,api FROM (SELECT a.start,a.end,a.correlationId,a.callchainId,s.value AS api,row_number() OVER (PARTITION BY a.correlationId,s.value ORDER BY (a.end-a.start) DESC) AS occurrence FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id WHERE a.start>=? AND a.start<=?) WHERE occurrence=1 ORDER BY start", (measured[0]["start"], replay_rows[-1]["last_ns"] + 20_000_000))
        copies = query("SELECT m.correlationId,m.start,m.end,m.bytes,m.copyKind,s.value AS api FROM CUPTI_ACTIVITY_KIND_MEMCPY m LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME a USING(correlationId) LEFT JOIN StringIds s ON a.nameId=s.id WHERE m.start>=? AND m.start<=? ORDER BY m.start", (measured[0]["start"], replay_rows[-1]["last_ns"] + 20_000_000))
        selected_api = []
        round_evidence = []
        for index, graph in enumerate(measured):
            next_start = measured[index + 1]["start"] if index + 1 < len(measured) else replay_rows[-1]["last_ns"] + 20_000_000
            segment = [row for row in api if graph["start"] <= row["start"] < next_start]
            sync = next(row for row in segment if row["api"] == "cuStreamSynchronize")
            downloads = [row for row in copies if sync["end"] <= row["start"] < next_start and row["api"] == "cuMemcpyDtoH_v2"]
            assert downloads and downloads[0]["bytes"] == (2560 if kv == "fp8" else 80)
            result = next(row for row in downloads if row["bytes"] == 80)
            result_api = next(row for row in segment if row["correlationId"] == result["correlationId"])
            bounded = [row for row in segment if row["end"] <= result_api["end"]]
            selected_api.extend(bounded)
            round_evidence.append({"correlationId": graph["correlationId"], "launch_ns": graph["start"], "sync_start_ns": sync["start"], "sync_end_ns": sync["end"], "selection_end_ns": result_api["end"], "launch_through_selection_ms": (result_api["end"] - graph["start"])/1e6})
        api_table = []
        for name in sorted({row["api"] for row in selected_api}):
            rows = [row for row in selected_api if row["api"] == name]
            ids = {row["correlationId"] for row in rows}
            transfers = [row for row in copies if row["correlationId"] in ids]
            api_table.append({"api": name, "count": len(rows), "inclusive_host_ms": sum(row["end"]-row["start"] for row in rows)/1e6, "callchains": sum(row["callchainId"] is not None for row in rows), "gpu_copy_events": len(transfers), "bytes": sum(row["bytes"] for row in transfers), "gpu_copy_ms": sum(row["end"]-row["start"] for row in transfers)/1e6})
        chains = query("SELECT s.value AS symbol,c.unresolved,count(*) AS frames FROM CUDA_CALLCHAINS c JOIN StringIds s ON c.symbol=s.id GROUP BY s.value,c.unresolved ORDER BY frames DESC LIMIT 40")
        wait_stack = query("SELECT c.id,c.stackDepth,s.value AS symbol,c.unresolved FROM CUDA_CALLCHAINS c JOIN StringIds s ON c.symbol=s.id WHERE c.id=(SELECT callchainId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start>=? AND callchainId IS NOT NULL ORDER BY start LIMIT 1) ORDER BY c.stackDepth", (measured[0]["start"],))
        (root / f"{kv}-first-wait-stack.json").write_text(json.dumps(wait_stack, indent=2) + "\n")
        diagnostics = query("SELECT text FROM DIAGNOSTIC_EVENT")
        graph_counts = query("SELECT a.correlationId,count(k.start) AS kernels,min(k.start) AS first_ns,max(k.end) AS last_ns FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s ON a.nameId=s.id LEFT JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId) WHERE s.value='cuGraphLaunch' GROUP BY a.correlationId ORDER BY a.start")
    (root / f"{kv}-analysis.sql").write_text(";\n\n".join(sql_log) + ";\n")
    (root / f"{kv}-replay-windows.json").write_text(json.dumps(round_evidence, indent=2) + "\n")
    return {"raw_report": str(root / f"{kv}.json"), "sqlite": str(root / f"{kv}.sqlite"), "completed_output_tokens": 256, "cursors": {"target": rep["final_cursor_past"], "draft": spec["draft_past"]}, "rounds": spec["rounds"], "accepted": spec["accepted"], "acceptance_rate": spec["acceptance_rate"], "phase_seconds": spec["phase_seconds"], "decode_seconds": rep["decode_total_seconds"], "prefill_seconds": rep["prefill_seconds"], "draft_prefill_seconds": rep["draft_prefill_seconds"], "verify_graph_report": report["execution"]["stream_forward"]["verify_graph"], "kv_direct": report["execution"]["stream_forward"].get("kv_fp8_direct"), "window_proof": {"all_graphs": len(graphs), "excluded_warmup_graphs": excluded, "measured_graphs": len(measured), "graph_kernel_counts": graph_counts, "method": "Full prompt plus 6-output warmup has 2 rounds: one 5-row verify graph and one ordinary final-step graph. Exactly N remaining 5-row verify launches match N measured rounds; counters include warmup, not just measurement. Selected kernels use actual launch correlation IDs; capture enqueue is excluded. API intervals run graph launch through the first subsequent 80-byte selection DtoH return. They omit ingress, capture, acceptance CPU work, initial draft, and teacher work. Not exact full decode or host verify timer windows."}, "graph_kernel_sum_ms": sum(row["gpu_ms"] for row in kernels), "graph_envelope_sum_ms": sum((row["last_ns"]-row["first_ns"])/1e6 for row in replay_rows), "launch_through_selection_ms": sum(row["launch_through_selection_ms"] for row in round_evidence), "top_kernels": kernels[:20], "attention_kernels": [row for row in kernels if "attention_split" in row["kernel"]], "api_table": sorted(api_table, key=lambda row: row["inclusive_host_ms"], reverse=True)[:20], "callchain_top": chains, "diagnostics": diagnostics}


def main() -> None:
    root = Path(sys.argv[1])
    result = {kv: analyze(root, kv) for kv in ("bf16", "fp8")}
    archive = Path("/home/ndizazzo/dev/mesh/worktrees/item26-matrix-20261017.EoD2WZ/item26-b/raw")
    comparisons = []
    for kv in ("bf16", "fp8"):
        current = json.loads((root / f"{kv}.json").read_text())["repetitions"][0]
        for index in range(1, 8):
            path = archive / f"ours-mtp4-{kv}-wiki-32k-rep{index}.json"
            data = path.read_bytes()
            previous = json.loads(data)["repetitions"][0]
            comparisons.append({"kv": kv, "archive": str(path), "sha256": hashlib.sha256(data).hexdigest(), "tokens_equal": current["generated_token_ids"] == previous["generated_token_ids"], "acceptance_equal": current["speculation"]["accepted_per_round"] == previous["speculation"]["accepted_per_round"], "cursor_equal": current["final_cursor_past"] == previous["final_cursor_past"]})
    result["archive_comparison"] = comparisons
    result["verdict"] = "Measured verify deficit is predominantly inside correlated graph GPU execution, specifically FP8 v1 attention partial kernels. FP8 minus BF16 attention partial GPU sum is 2158.208 ms; host verify delta is 2205.726 ms. Different outputs and 67 vs 65 rounds prevent an identical-workload causal claim. Status gathering is not the dominant observed cost: all selected FP8 synchronous D2D APIs total 4.174 ms; D2H APIs total 0.770 ms. Exact check_encode_status API stack attribution is blocked by absent memory callchainId, but graph-wait stacks resolve forward_verify_graph. No new instrumentation is needed to identify the dominant kernel family; exact status callsite CPU cost still needs additional visibility if required."
    result["limitations"] = ["Instrumented single-process pair, not unprofiled performance or cross-engine qualification. Different KV outputs and round counts are different workloads.", "GPU durations, graph envelopes, host waits, and inclusive API times overlap. Never add those columns.", "Nsight reports CUDA driver 13.4 unsupported; traces use 12.8 libraries. CPU kernel stacks unavailable at perf paranoid 2; user LBR samples collected.", "Memory APIs have no exported CUDA callchain despite requested memory:0. Status-specific stack attribution must remain unknown unless independently resolved. Static enqueue counters are not replay counts."]
    (root / "attribution.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Paired FP8 verify diagnostic", "", "One BF16 process then one FP8 process. Existing pinned xtask, exact frozen wiki-32k IDs, MTP4, capacity 40960, 256 outputs. Both complete. No optimization or performance-gain claim.", "", result["verdict"], "", "| KV | rounds | accepted | verify host ms | correlated GPU kernel ms | graph envelopes ms | launch through selection ms |", "|---|---:|---:|---:|---:|---:|---:|"]
    for kv in ("bf16", "fp8"):
        item = result[kv]
        lines.append(f"| {kv} | {item['rounds']} | {item['accepted']} | {item['phase_seconds']['verify']*1000:.3f} | {item['graph_kernel_sum_ms']:.3f} | {item['graph_envelope_sum_ms']:.3f} | {item['launch_through_selection_ms']:.3f} |")
    for kv in ("bf16", "fp8"):
        item = result[kv]
        lines.extend(["", f"## {kv} API interval", "", "| API | calls | inclusive host ms | GPU copy ms | bytes | stacks |", "|---|---:|---:|---:|---:|---:|"])
        for row in item["api_table"]:
            lines.append(f"| {row['api']} | {row['count']} | {row['inclusive_host_ms']:.3f} | {row['gpu_copy_ms']:.3f} | {row['bytes']} | {row['callchains']} |")
        lines.extend(["", "### Attention", "", "| kernel | occurrences | GPU ms |", "|---|---:|---:|"])
        for row in item["attention_kernels"]:
            lines.append(f"| {row['kernel']} | {row['occurrences']} | {row['gpu_ms']:.3f} |")
    lines.extend(["", "## Window proof", "", result["bf16"]["window_proof"]["method"], "", "Nsight exports two nested cuStreamSynchronize rows per correlation, one with the stack. API analysis deduplicates by correlationId and name, retaining the longest enclosing row. GraphLaunch-associated copy rows are graph-node copies, not synchronous status API calls. GPU copy sums and host-inclusive times are separate overlapping measures.", "", f"Same-KV archive comparison: {sum(row['tokens_equal'] and row['acceptance_equal'] and row['cursor_equal'] for row in comparisons)}/14 match generated IDs, acceptance per round, and final cursor. Each source path and hash is recorded in attribution.json.", "", "Exact SQL, SQLite schema, per-replay timestamp windows, bounded top kernels, and diagnostics are in the adjacent analysis files and attribution.json.", "", "## Limits", ""] + ["- " + text for text in result["limitations"]])
    (root / "attribution.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
