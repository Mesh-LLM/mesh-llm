# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# Run: python3 classify.py
import json
import sqlite3
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
queries = {
    "apis": "SELECT r.*,s.value AS name FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId=s.id ORDER BY r.start",
    "kernels": "SELECT k.*,s.value AS name FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start",
    "events": "SELECT * FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT",
    "copies": "SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start",
    "diagnostics": "SELECT * FROM DIAGNOSTIC_EVENT ORDER BY timestamp",
}
(root / "queries.sql").write_text(";\n".join(queries.values()) + ";\n")
with sqlite3.connect(f"file:{root / 'trace.sqlite'}?mode=ro", uri=True) as db:
    db.row_factory = sqlite3.Row
    data = {name: [dict(row) for row in db.execute(query)] for name, query in queries.items()}
apis = data["apis"]
kernels = data["kernels"]
records = [row for row in apis if row["name"] == "cuEventRecord"]
syncs = [row for row in apis if row["name"] == "cuEventSynchronize"]
launches = {row["correlationId"]: row for row in apis if row["name"] == "cuLaunchKernel"}
event_ids = {row["correlationId"]: row["eventId"] for row in data["events"]}
assert len(records) == 960 and len(syncs) == 480
current = json.loads((root / "device-result.json").read_text())
initial = json.loads((root / "analysis-initial.json").read_text())
arms = current["timing"]["ab_order"]
sequence = []
for round_index in range(3):
    for order_index in range(2):
        indices = range(4) if order_index == 0 else reversed(range(4))
        for arm_index in indices:
            for sample_index in range(20):
                sequence.append((round_index, order_index, arm_index, sample_index))
patterns = [
    ["attention_split_fine_fp8", "attention_split_reduce_bf16"],
    ["attention_split_fine_bf16_v2", "attention_split_reduce_bf16"],
    ["kv_fp8_decode_bf16_width256"] * 2,
    ["kv_fp8_decode_bf16_width256"] * 2 + ["attention_split_fine_bf16_v2", "attention_split_reduce_bf16"],
]
samples = []
for index, (round_index, order_index, arm_index, sample_index) in enumerate(sequence):
    begin, end = records[2 * index:2 * index + 2]
    selected = [kernel for kernel in kernels
                if begin["end"] <= launches[kernel["correlationId"]]["start"] < end["start"]]
    assert [kernel["name"] for kernel in selected] == patterns[arm_index]
    assert begin["globalTid"] == end["globalTid"] == syncs[index]["globalTid"]
    assert begin["start"] < end["start"] <= syncs[index]["start"]
    assert event_ids[begin["correlationId"]] != event_ids[end["correlationId"]]
    assert len({kernel["streamId"] for kernel in selected}) == 1
    assert all(left["end"] <= right["start"] for left, right in zip(selected, selected[1:]))
    kernel_sum = sum(kernel["end"] - kernel["start"] for kernel in selected) / 1000
    span = (selected[-1]["end"] - selected[0]["start"]) / 1000
    envelope = current["timing"]["raw_rounds_us"][round_index][order_index][arm_index][sample_index]
    gaps = []
    for left, right in zip(selected, selected[1:]):
        api = launches[right["correlationId"]]
        gaps.append({"gap_us": (right["start"] - left["end"]) / 1000,
                     "next_launch_entry_after_previous_kernel_end_us": (api["start"] - left["end"]) / 1000})
    copies = [copy for copy in data["copies"]
              if selected[0]["start"] <= copy["start"] < selected[-1]["end"]]
    assert not copies
    samples.append({"index": index, "round": round_index, "order": order_index,
                    "sample_in_block": sample_index, "scope": arms[arm_index],
                    "event_record_api_start_ns": begin["start"], "event_record_api_end_ns": end["end"],
                    "event_ids": [event_ids[begin["correlationId"]], event_ids[end["correlationId"]]],
                    "event_envelope_us": envelope, "kernel_sum_us": kernel_sum,
                    "kernel_span_us": span, "interkernel_idle_us": span - kernel_sum,
                    "envelope_minus_kernel_sum_us": envelope - kernel_sum,
                    "event_sync_api_us": (syncs[index]["end"] - syncs[index]["start"]) / 1000,
                    "gaps": gaps, "kernels": selected})
(root / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
summary = {}
for arm in arms:
    chosen = [sample for sample in samples if sample["scope"] == arm]
    assert len(chosen) == 120
    summary[arm] = {field: {"min": min(values), "median": median(values), "max": max(values)}
                    for field in ("kernel_sum_us", "kernel_span_us", "interkernel_idle_us",
                                  "event_envelope_us", "event_sync_api_us", "envelope_minus_kernel_sum_us")
                    for values in [[sample[field] for sample in chosen]]}
counts = json.loads((root / "api-counts.json").read_text())
kernel_durations = {}
for name in sorted({kernel["name"] for sample in samples for kernel in sample["kernels"]}):
    values = [(kernel["end"] - kernel["start"]) / 1000 for sample in samples
              for kernel in sample["kernels"] if kernel["name"] == name]
    kernel_durations[name] = {"count": len(values), "min_us": min(values),
                              "median_us": median(values), "max_us": max(values)}
late_gaps = [{"sample": sample["index"], **gap} for sample in samples for gap in sample["gaps"]
             if gap["next_launch_entry_after_previous_kernel_end_us"] > 100]
warnings = [row for row in data["diagnostics"] if row["severity"] >= 2]
result = {
    "trace_invocations": 1, "target_exit": int((root / "target.exit").read_text()),
    "profiler_exit": int((root / "command.exit").read_text()),
    "correctness_check_exit": int((root / "check.exit").read_text()),
    "cleanup": json.loads((root / "cleanup.json").read_text()),
    "initial_runner_exit": json.loads((root / "task-exit.json").read_text()),
    "offline_analysis_recovery": "v1 failed on timestamp-free event table; v2/classify succeeded without reprofile",
    "unchanged_fixtures_and_correctness": initial["five_correctness_objects_identical"],
    "api_visibility": counts,
    "missing_apis": ["cuEventElapsedTime", "cuCtxPushCurrent", "cuCtxPopCurrent"],
    "event_attribution": "480 host-record pairs and launch groups resolved; exact GPU event-pair timestamp attribution INCOMPLETE",
    "timestamp_limit": "CUDA_EVENT table has IDs and correlation IDs but no start/end timestamps; elapsed API absent",
    "sample_mapping": "960 ordered records bracket exactly expected 2/2/2/4 launches in all 24 blocks; excludes all correctness/warmup kernels",
    "selected_kernels": sum(len(sample["kernels"]) for sample in samples),
    "excluded_kernels": len(kernels) - sum(len(sample["kernels"]) for sample in samples),
    "summary": summary, "kernel_durations": kernel_durations, "envelopes": initial["envelopes"],
    "late_submission_gaps_over_100us": late_gaps, "warnings": warnings,
    "qualification": "bounded synthetic correctness only; no confidence interval, model gain, race/sanitizer or model qualification",
}
(root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
lines = ["# Bounded eager FP8 trace", "", "One Nsight invocation. Target 0, profiler 0, unchanged checker 0/PASS.",
         "Five correctness objects and all fixture hashes exactly match operator-a; 120 samples/scope.",
         "Initial managed runner exited 1 only because offline analyzer assumed every CUPTI table had start.",
         "Original failure retained. Offline v2/classify recovery does not rerun the workload.",
         "Cleanup: owned groups reaped; ninfer active, Comfy inactive; health HTTP 200.",
         "", "## Visibility", "cuEventRecord 960, cuEventSynchronize 480, cuLaunchKernel 1342, DtoH 2369 visible.",
         "cuEventElapsedTime and context push/pop absent. CUDA_EVENT IDs exist, GPU event timestamps do not.",
         "Exact GPU event-pair attribution INCOMPLETE. Host-record launch grouping is resolved.",
         "All 480 host pairs match 2/2/2/4 launch patterns and source AB/BA 20-sample blocks.",
         f"Selected 1200 kernels; excluded {result['excluded_kernels']} correctness/setup/warmup kernels.",
         "Driver 13.4 unsupported warning retained in diagnostics; collection used 12.8 libraries.",
         "", "## Durations in microseconds", "Scope | kernel sum min/median/max | event envelope min/median/max | idle median/max", "--- | --- | --- | ---"]
for arm in arms:
    def triple(field: str) -> str:
        return "/".join(f"{summary[arm][field][key]:.3f}" for key in ("min", "median", "max"))
    idle = summary[arm]["interkernel_idle_us"]
    lines.append(f"{arm} | {triple('kernel_sum_us')} | {triple('event_envelope_us')} | {idle['median']:.3f}/{idle['max']:.3f}")
lines += ["", "Kernel sums are sequential here, with explicit non-overlap assertions; idle is span minus sum.",
          "API sync waits are separate and are not added to kernels, copies, or event envelopes.",
          f"Observed {len(late_gaps)} interkernel gaps with next host launch entering >100us after previous kernel ended.",
          "No >100us late-submission interkernel gap is established; host-delay causation remains a hypothesis.",
          "Direct kernel cost is tight here; BF16/decode/combined kernel maxima themselves vary substantially.",
          "This trace does not reproduce the original millisecond medians or explain their cause.",
          "No copies occur within selected first-to-last kernel spans. Event-boundary idle remains unresolved.",
          "Full decoded readbacks, about 160MiB/sample, remain outside event intervals and perturb execution.",
          "Profiler medians differ materially from original medians; do not treat this run as a speedup result.",
          "Original raw arrays and new arrays remain in their device-result.json files.",
          "Whole-model graph 2182/174us observation uses graph-position variants/different paths; not compared.",
          "No confidence interval, gain, model qualification, or race/sanitizer claim follows."]
assert len(lines) <= 80
(root / "report.md").write_text("\n".join(lines) + "\n")
