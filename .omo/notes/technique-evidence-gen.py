#!/usr/bin/env python3
"""Assemble technique-evidence.json (schema ninfer-technique-evidence-v1) for
verify-techniques.sh from evidence files that already exist.

Rules: every file reference is hashed from its actual bytes, and nothing is
measured or invented here. A row gets a `runtime` reference only when a real
`ninfer-technique-runtime-v1` report is found under --runtime-dir. Today none
exists, so every row has `runtime: null` and stays incomplete. Status values
come from the 2026-10-29 audit (.omo/notes/technique-gaps.md) and are never
`matched` or `superior` unless a bound runtime report says so.

Parity inputs bind the closest real gate artifacts (the phase-b
recovered-live-parity-producer-proof gate, its samples/quality, and the live
producer manifest). They are not a final-engine-parity PASS, and the checker is
expected to reject them.

Usage (on Carrack, where the parity artifacts live):
  python3 technique-evidence-gen.py --source-root TREE --kd KD_DIR \
      --evidence-root /data/parity4-evidence-20261025 --rt RT --output FILE
"""
import argparse
import hashlib
import json
import os
import sys

PIN = "2c94555b8a74c3feff25df8a50b767c22961e559"
MODEL = "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"
SF = "crates/mesh-specialize/src/kernels/cuda/stream_forward"
K = "crates/mesh-specialize/src/kernels"

# mechanism, audit status, implementation [(repo path, symbol)], background KD evidence
ROWS = [
    ("Draft FC", "inferior",
     [(f"{K}/mtp_q8_prefill_schedule.rs", "fc_launch")],
     ["fc-vector-model-application.json", "fc-vector-first-bf16-8k-application.json",
      "fc-vector-strict-focused-safety.json", "fc-c8-pipeline-offline-resources.json",
      "fc-assembly-observations.md"]),
    ("Prompt attention", "unmeasured",
     [(f"{K}/kv_fp8_prompt_mma_v3.rs", "entries")],
     ["quality-fp8-context4096-decode-summary.json", "quality-fp8-context4096-verify-summary.json"]),
    ("Quantization", "unmeasured",
     [(f"{SF}/prefill_fp8_quantize.rs", "Mode::current"),
      ("crates/mesh-specialize/kernels/nvptx/fp8_quantize_rows_reciprocal.rs",
       "fp8_quantize_bf16_rows_reciprocal")],
     []),
    ("Prefill normalization", "unmeasured",
     [("crates/mesh-specialize/kernels/nvptx/norm_prefill.rs", "residual_body")],
     ["norm-rsqrt-checkpoint.md"]),
    ("GDN normalization/gating", "unmeasured",
     [(f"{SF}/gdn_fusion_schedule.rs", "current")],
     ["quality-fp8-context4096-decode-summary.json", "quality-fp8-context4096-verify-summary.json",
      "continuation-divergence.md"]),
    ("GDN convolution precision", "inferior",
     [(f"{SF}/gdn_record/fp32_window.rs", "resolve")],
     []),
    ("GDN recurrence/recovery", "inferior",
     [(f"{SF}/gdn_record/recovery_capture.rs", "Capture")],
     ["canonical-full-boundary-matrix-summary.json", "canonical-bf16-eager-failure-observation.json",
      "canonical-bf16-graph-failure-observation.json", "canonical-fp8-eager-failure-observation.json",
      "canonical-fp8-graph-failure-observation.json", "canonical-midround-eos-negative.json",
      "default-vs-canonical-request-ab.json"]),
    ("Verify projections", "inferior",
     [(f"{SF}/verify_schedule.rs", "schedule")],
     ["pinned-verify-shape-ledger-20261026.md", "default-vs-canonical-request-ab.json",
      "post-reboot-kernel-observations.json", "shared-kernel-offline-resource-summary.json"]),
    ("Graph/device control", "unmeasured",
     [(f"{SF}/verify_graph.rs", "admit"), (f"{SF}/decode_graph.rs", "record")],
     ["interleaving-checkpoint.json", "canonical-bf16-graph-boundary-summary.json",
      "canonical-fp8-graph-boundary-summary.json", "paged-explicit-graph-identity-observation.json",
      "explicit-graph-replay-receipt.md"]),
    ("Session initialization/reuse", "unmeasured",
     [(f"{K}/cuda/resident_state/backing.rs", "Storage::current")],
     ["canonical-full-boundary-matrix-summary.json", "boundary-batch-loader-host-gates.json",
      "boundary-batch-loader-native-gates.json", "interleaving-checkpoint.json",
      "canonical-bf16-failure-cleanup.md"]),
    ("Scheduler/executor", "unmeasured",
     [(f"{SF}/executor.rs", "Backend")],
     ["live-scheduler-prefix-four-partition-proof.json"]),
    ("Context/cache ownership", "unmeasured",
     [(f"{K}/cuda/driver_vmm.rs", "PagePlan")],
     ["paged-fork-prefix-model-proof.json", "paged-explicit-graph-identity-observation.json"]),
    ("Prefix reuse", "unmeasured",
     [(f"{SF}/prefix_checkpoint.rs", "Plan")],
     ["paged-fork-prefix-model-proof.json", "live-scheduler-prefix-four-partition-proof.json",
      "live-prefix-scheduler-bf16-eager-observation.json"]),
    ("Sampling", "unmeasured",
     [(f"{SF}/stochastic.rs", "DraftState::round")],
     ["optimized-sampling-real-logit-oracle.json", "sampling-real-logit-summary.json",
      "sampled-mtp-live-request-summary.json", "sampling-oracle-ownership-gates.json"]),
    ("Benchmark semantics", "unmeasured",
     [("tools/xtask/src/specialize/parity_contract/validate.rs", "validate"),
      ("tools/xtask/src/specialize/parity_contract/statistics.rs", "verdict")],
     ["statistics-certification.md", "ptx-export-verification.md", "actual-raw-resource-identity.json"]),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ref(path, unresolved, **extra):
    if not os.path.isfile(path):
        unresolved.append(path)
        return None
    return {"path": os.path.realpath(path), "sha256": sha256(path), **extra}


def find_runtime(runtime_dir, mechanism):
    if not runtime_dir or not os.path.isdir(runtime_dir):
        return None
    hits = []
    for base, _, names in os.walk(runtime_dir):
        for name in names:
            if not name.endswith(".json"):
                continue
            path = os.path.join(base, name)
            try:
                with open(path) as f:
                    doc = json.load(f)
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and doc.get("schema") == "ninfer-technique-runtime-v1" \
                    and doc.get("mechanism") == mechanism:
                hits.append((path, doc))
    if len(hits) > 1:
        sys.exit(f"ambiguous runtime reports for {mechanism}: {[p for p, _ in hits]}")
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True, help="source tree with the bound implementation files")
    ap.add_argument("--kd", required=True, help="KNOWLEDGE/evidence/parity4-20261025 directory")
    ap.add_argument("--evidence-root", required=True, help="/data/parity4-evidence-20261025")
    ap.add_argument("--rt", required=True, help="parity4 worktree root holding inputs/")
    ap.add_argument("--runtime-dir", default=None,
                    help="directory searched for real ninfer-technique-runtime-v1 reports")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    unresolved = []
    gate_dir = os.path.join(a.evidence_root, "recovered-live-parity-producer-proof")
    parity = {
        "report": ref(os.path.join(gate_dir, "gate.json"), unresolved),
        "manifest": ref(os.path.join(a.rt, "inputs", "live-producer-manifest.json"), unresolved),
        "samples": ref(os.path.join(gate_dir, "samples.json"), unresolved),
        "quality": ref(os.path.join(gate_dir, "quality.json"), unresolved),
    }
    parity_facts = {}
    if parity["report"]:
        with open(parity["report"]["path"]) as f:
            g = json.load(f)
        parity_facts = {
            "claim": g.get("claim"), "verdict": g.get("verdict"),
            "incomplete_reasons": len(g.get("incomplete") or []),
            "gating_metrics": sum(1 for m in g.get("metrics") or [] if m.get("gating") is True),
        }

    rows = []
    for mechanism, status, impl, background in ROWS:
        implementation = []
        for rel, symbol in impl:
            r = ref(os.path.join(a.source_root, rel), unresolved, symbol=symbol, repo_path=rel)
            if r:
                implementation.append(r)
        bg = []
        for name in background:
            r = ref(os.path.join(a.kd, name), unresolved)
            if r:
                bg.append({"kd_file": name, "sha256": r["sha256"]})
        found = find_runtime(a.runtime_dir, mechanism)
        runtime = None
        if found:
            path, doc = found
            runtime = {"path": os.path.realpath(path), "sha256": sha256(path)}
            # A real comparison report owns the status; never upgrade without one.
            status = doc.get("result", status)
        rows.append({
            "mechanism": mechanism,
            "status": status,
            "implementation": implementation,
            "runtime": runtime,
            "background_evidence": bg,
            "note": None if runtime else
            "no ninfer-technique-runtime-v1 report exists; background evidence is ours-only or Markdown",
        })

    out = {
        "schema": "ninfer-technique-evidence-v1",
        "reference_head": PIN,
        "model_sha256": MODEL,
        "parity": parity,
        "parity_binding_note": "closest real gate artifacts, not a final-engine-parity PASS",
        "parity_facts": parity_facts,
        "rows": rows,
        "unresolved_files": unresolved,
    }
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1, sort_keys=False)
        f.write("\n")
    print(f"wrote {a.output}: {len(rows)} rows, "
          f"{sum(1 for r in rows if r['runtime'])} with runtime reports, "
          f"{len(unresolved)} unresolved files", file=sys.stderr)


if __name__ == "__main__":
    main()
