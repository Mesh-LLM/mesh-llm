#!/usr/bin/env python3
"""Build the 8 non-NLL quality rows (ninfer-parity-v2 QualityRow schema) from the raw
artifacts written by quality-rows-run.sh. CPU only.

    python3 quality-rows-build.py EVIDENCE_ROOT MANIFEST BUNDLE_DIR TOKENIZER_JSON

Writes EVIDENCE_ROOT/rows/<receipt_id>.json (per-row evidence binding every artifact hash)
and EVIDENCE_ROOT/quality-rows.json (the rows). Row raw_output_sha256 = sha256 of the
per-row evidence file. A missing artifact yields completed=false (gate: INCOMPLETE), a
failed process or threshold yields a row the gate scores as FAIL; nothing is defaulted
to a pass.
"""
import hashlib
import json
import os
import re
import sys

OUT, MANIFEST, BUNDLE, TOKENIZER = sys.argv[1:5]
SCHEMA = "ninfer-parity-v2"
SPECIAL_MIN = 248044  # first special/control ID (<|endoftext|>); run-qualification.sh:456
# Answer text for each pinned short chat fixture (inputs/short-eos-fixtures/manifest.json user_text).
TASK_ANSWERS = {"ok": "OK", "digit": "4", "planet": "Earth", "yes": "Yes"}
NINFER_PIN = "2c94555b8a74c3feff25df8a50b767c22961e559"
# The boundary harness also demands ordinary == speculative IDs (compare.rs trials). The manifest
# declares speculative_identity=quality, which waives exactly that check (matched-runner-contract.md);
# a case whose ONLY harness error is this message still counts for state/sanitizer evidence.
RT_INPUTS = "/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs"
IDENTITY_ONLY = "ordinary/speculative continuation mismatch"
# QualityEvidence is serde-tagged by variant (model.rs:230): the three sanitizer kinds share `sanitizer`.
EVIDENCE_TAG = {"memcheck": "sanitizer", "synccheck": "sanitizer", "racecheck": "sanitizer"}


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    with open(path) as f:
        return json.load(f)


def rc_of(stem):
    try:
        return int(open(stem + ".rc").read().strip())
    except (OSError, ValueError):
        return None


def first_failure(rcs):
    """None if any process did not record an exit, else the first nonzero exit, else 0."""
    if any(rc is None for rc in rcs):
        return None
    return next((rc for rc in rcs if rc != 0), 0)


def artifact(paths, path):
    if os.path.isfile(path):
        paths[os.path.relpath(path, OUT)] = sha_file(path)
        return True
    return False


manifest = load(MANIFEST)
ours = manifest["builds"]["ours"]
keys = {(k["kind"], k["kv"]): k for k in manifest["required_quality"] if k["kind"] != "nll"}
assert len(keys) == 8, f"expected 8 non-NLL keys, found {len(keys)}"
# The rows must come from the manifest's ours build, not any other bundle.
bundle_identity = {
    "source_revision": open(os.path.join(BUNDLE, "SOURCE_REVISION")).read().strip(),
    "executable_sha256": sha_file(os.path.join(BUNDLE, "xtask")),
    "ptx_sha256": sha_file(os.path.join(BUNDLE, "probes.ptx")),
}
for field, value in bundle_identity.items():
    if ours[field] != value:
        sys.exit(f"bundle {field} {value} differs from manifest ours {ours[field]}")
cells = {(c["key"]["profile"], c["key"]["input_tokens"]): c for c in manifest["cells"]}
os.makedirs(os.path.join(OUT, "rows"), exist_ok=True)
rows = []


def emit(kind, kv, evidence, rcs, completed, dispatch, binding):
    key = keys[(kind, kv)]
    rid = f"quality-{kind}-{kv}-{key['mode']}-{key['case']}"
    exit_code = first_failure(rcs) if completed else None
    record = {"schema": "quality-row-evidence-v1", "key": key, "receipt_id": rid,
              "bundle": bundle_identity, "exit_codes": rcs, **binding}
    path = os.path.join(OUT, "rows", rid + ".json")
    with open(path, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    raw = sha_file(path) if completed else None
    rows.append({"schema": SCHEMA, "key": key, "receipt_id": rid,
                 "source_sha256": ours["source_tree_sha256"], "raw_output_sha256": raw,
                 "exit_code": exit_code, "completed": completed,
                 "dispatch_count": dispatch, "evidence": {"kind": EVIDENCE_TAG.get(kind, kind), **evidence}})


# --- generation: matrix cell prompts, MTP4 candidate vs plain (MTP0) control, same KV ---------
def loop8(t):
    # Any 8-gram repeated three times in a row (quality-gates.md "Generation procedure";
    # same predicate as run-qualification.sh:452-455).
    return any(all(t[i + j] == t[i + 8 + j] == t[i + 16 + j] for j in range(8))
               for i in range(max(len(t) - 23, 0)))


def runaway(t):
    # Eight consecutive special tokens (run-qualification.sh:456-457).
    return any(all(x >= SPECIAL_MIN for x in t[i:i + 8]) for i in range(max(len(t) - 7, 0)))


for kv in ("bf16", "fp8"):
    paths, rcs, per_prompt, complete, rounds = {}, [], {}, True, 0
    for n in (512, 106):
        ids = {}
        for arm, profile in (("control", f"{kv}-off"), ("candidate", f"{kv}-mtp4")):
            stem = os.path.join(OUT, "gen", f"{profile}-{n}")
            rcs.append(rc_of(stem))
            measured, raw = os.path.join(stem, "measured.json"), os.path.join(stem, "raw.json")
            if not (artifact(paths, measured) and artifact(paths, raw)):
                complete = False
                continue
            receipt = load(measured)
            ok = (receipt.get("completed") is True
                  and receipt["prompt_token_ids"] == cells[(profile, n)]["prompt_token_ids"]
                  and receipt["build"]["executable_sha256"] == ours["executable_sha256"]
                  and receipt["build"]["ptx_sha256"] == ours["ptx_sha256"])
            if not ok:
                rcs.append(1)  # receipt does not bind the frozen prompt / final bundle
            ids[arm] = receipt["generated_token_ids"]
            if arm == "candidate" and n == 512:
                spec = (load(raw)["repetitions"][0].get("speculation") or {})
                rounds = int(spec.get("rounds") or 0)
        if len(ids) == 2:
            per_prompt[n] = {
                "control_len": len(ids["control"]), "candidate_len": len(ids["candidate"]),
                "candidate_runaway": runaway(ids["candidate"]),
                "control_loop8": loop8(ids["control"]), "candidate_loop8": loop8(ids["candidate"]),
                "first_divergence": next((i for i, (a, b) in enumerate(zip(ids["control"], ids["candidate"])) if a != b), None),
                "ids": ids}
    complete = complete and len(per_prompt) == 2
    main = per_prompt.get(512, {"ids": {"control": [], "candidate": []}})
    evidence = {
        "token_ids": main["ids"]["candidate"], "control_token_ids": main["ids"]["control"], "mtp": True,
        "runaway_special_tokens": any(p["candidate_runaway"] for p in per_prompt.values()),
        "novel_repeated_eightgram": any(p["candidate_loop8"] and not p["control_loop8"] for p in per_prompt.values()),
    }
    # The 106-token prompt is gated by the same flags; it also must emit all 256 outputs.
    if any(p["candidate_len"] != 256 or p["control_len"] != 256 for p in per_prompt.values()):
        rcs.append(1)
    summary = {n: {k: v for k, v in p.items() if k != "ids"} for n, p in per_prompt.items()}
    emit("generation", kv, evidence, rcs, complete, rounds,
         {"scenario": "parity-bench-ours on the frozen matrix cells "
                      f"{kv}-mtp4 vs {kv}-off at 512 (row IDs) and 106 tokens, 256 outputs",
          "per_prompt": summary, "artifacts": paths})

# --- task: exact-match answers on the pinned short chat fixtures --------------------------
vocab = load(TOKENIZER)["model"]["vocab"]
tok_sha = sha_file(TOKENIZER)
paths, rcs, items, complete = {}, [], {}, tok_sha == ours["tokenizer_sha256"]
answer_ids = {name: vocab.get(text) for name, text in TASK_ANSWERS.items()}
complete = complete and all(isinstance(v, int) for v in answer_ids.values())
fixtures = load(os.path.join(OUT, "task", "fixtures.json")) if os.path.isfile(os.path.join(OUT, "task", "fixtures.json")) else None
complete = complete and fixtures is not None
adapter_stem = os.path.join(OUT, "task", "ninfer")
rcs.append(rc_of(adapter_stem))
adapter_report = os.path.join(adapter_stem, "adapter-report.json")
reference = None
if artifact(paths, adapter_report):
    reference = load(adapter_report)
    if reference.get("reference_head") != NINFER_PIN or reference.get("completed") is not True:
        rcs.append(1)
else:
    complete = False
for index, name in enumerate(TASK_ANSWERS):
    item = {"answer_id": answer_ids[name]}
    prompt = fixtures["prompts"][name] if fixtures else None
    for arm in ("control", "candidate"):
        stem = os.path.join(OUT, "task", f"ours-{arm}-{name}")
        rcs.append(rc_of(stem))
        if not artifact(paths, stem + ".json"):
            complete = False
            continue
        report = load(stem + ".json")
        if report.get("completed") is not True or report.get("prompt_token_ids") != prompt \
                or report.get("executable_sha256") != ours["executable_sha256"]:
            rcs.append(1)
        item[arm] = report["repetitions"][0]["generated_token_ids"]
    if reference is not None:
        rep = reference["repetitions"][index]
        if rep["prompt_token_ids"] != prompt:
            rcs.append(1)
        item["reference"] = rep["generated_token_ids"]
    for arm in ("control", "candidate", "reference"):
        ids = item.get(arm)
        item[f"{arm}_correct"] = bool(ids) and ids[0] == item["answer_id"]
    items[name] = item
complete = complete and all(all(a in i for a in ("control", "candidate", "reference")) for i in items.values())
correct = {arm: complete and all(i[f"{arm}_correct"] for i in items.values())
           for arm in ("control", "candidate", "reference")}
emit("task", "bf16", {"control_correct": correct["control"], "candidate_correct": correct["candidate"],
                      "reference_correct": correct["reference"]},
     rcs, complete, sum(len([a for a in ("control", "candidate", "reference") if a in i]) for i in items.values()),
     {"scenario": "exact-match first answer token on the 4 pinned short chat fixtures; "
                  "control=ours bf16 plain, candidate=ours bf16 MTP4, reference=NInfer adapter bf16 plain; "
                  "an arm is correct only if every item is correct",
      "tokenizer_sha256": tok_sha, "items": items, "artifacts": paths})

# --- operator: independent operator-check suite on the final bundle ------------------------
GUARD = re.compile(r"guard|intact|untouched|unchanged")


def guard_values(node, acc):
    if isinstance(node, dict):
        for key, value in node.items():
            # prefill_fused_quant_trial.rs:75 reports omitted_plane_untouched = omitted && mismatches == 0,
            # so it is false by design on every plane the kernel writes. It is a guard only where the plane
            # is omitted, which is exactly when the same report's bitwise_byte_mismatches counts
            # non-poison bytes; that count and `guards` are already checked through all_passed.
            if key == "omitted_plane_untouched":
                continue
            if isinstance(value, bool) and GUARD.search(key):
                acc.append((key, value))
            guard_values(value, acc)
    elif isinstance(node, list):
        for value in node:
            guard_values(value, acc)
    return acc


checks = [line.strip() for line in open(os.path.join(OUT, "operator", "checks.txt"))] \
    if os.path.isfile(os.path.join(OUT, "operator", "checks.txt")) else []
paths, rcs, results, complete = {}, [], {}, bool(checks)
for check in checks:
    stem = os.path.join(OUT, "operator", check)
    rcs.append(rc_of(stem))
    if not artifact(paths, stem + ".json"):
        complete = False
        results[check] = {"report": False}
        continue
    report = load(stem + ".json")
    guards = guard_values(report, [])
    results[check] = {"all_passed": report.get("all_passed") is True,
                      "guard_fields": len(guards), "guard_false": sorted({k for k, v in guards if not v})}
within = complete and all(r.get("all_passed") for r in results.values())
guards_intact = complete and all(not r.get("guard_false") for r in results.values()) \
    and sum(r.get("guard_fields", 0) for r in results.values()) > 0
emit("operator", "bf16", {"within_bound": within, "guards_intact": guards_intact}, rcs, complete,
     len([c for c in checks if os.path.isfile(os.path.join(OUT, "operator", c + ".json"))]),
     {"scenario": "every operator check in run-qualification.sh operators() plus the checks of the "
                  "promoted defaults, --ptx final bundle, --device 0",
      "checks": results, "artifacts": paths})


# --- boundary receipts shared by the state and sanitizer rows ------------------------------
def blob(b):
    return None if b is None else b["sha256"]


def state_hashes(state):
    if state is None:
        return None
    return (state["past"], state["capacity"], state["poisoned"],
            [(r["range"]["name"], r["range"]["offset"], r["range"]["bytes"], r["data"]["sha256"]) for r in state["regions"]])


def boundary_receipt(case_path, expected_n):
    """Independent run-vs-skip comparison of every recorded defined-state hash."""
    case = load(case_path)
    request = case["request"]
    n = len(request["tokens"])
    chunks = [(f, min(request["chunk_rows"], n - f)) for f in range(0, n, request["chunk_rows"])]
    expected = 2 * (len(chunks) + 1)
    observed, equal, dispatch = 0, True, 0
    trials = [case.get("run") or {}, case.get("skip") or {}]
    for trial in trials:
        bs = trial.get("boundaries") or []
        for i, (first, rows_) in enumerate(chunks):
            if i < len(bs) and (bs[i]["index"], bs[i]["first"], bs[i]["rows"]) == (i, first, rows_) \
                    and bs[i]["target"]["past"] == first + rows_:
                observed += 1
        if len(bs) == len(chunks) + 1 and bs[-1]["phase"] == "draft_initialized" \
                and (bs[-1].get("draft") or {}).get("past") == n:
            observed += 1
        dispatch += sum(len(b["dispatch"]["body_entries"]) for b in bs)
    run_b, skip_b = trials[0].get("boundaries") or [], trials[1].get("boundaries") or []
    if len(run_b) != len(skip_b) or not run_b:
        equal = False
    for a, b in zip(run_b, skip_b):
        equal &= (state_hashes(a["target"]) == state_hashes(b["target"])
                  and state_hashes(a.get("draft")) == state_hashes(b.get("draft"))
                  and blob(a["hidden"]) == blob(b["hidden"])
                  and blob(a.get("terminal_logits")) == blob(b.get("terminal_logits"))
                  and a.get("terminal_token") == b.get("terminal_token"))
    ca, cb = trials[0].get("continuation"), trials[1].get("continuation")
    if ca and cb:
        equal &= (state_hashes(ca["target"]) == state_hashes(cb["target"])
                  and state_hashes(ca["draft"]) == state_hashes(cb["draft"]))
    else:
        equal = False
    return {"prompt_tokens": n, "expected_prompt_tokens": expected_n, "path": request["path"],
            "harness_all_passed": case.get("all_passed") is True, "harness_error": case.get("error"),
            "hash_equal": bool(equal), "boundaries_expected": expected,
            "boundaries_observed": observed, "body_dispatches": dispatch}


def harness_ok(receipt):
    return receipt["harness_all_passed"] or receipt["harness_error"] == IDENTITY_ONLY


def boundary_rc(rc, receipts):
    """xtask exits 1 when any case fails the harness; keep that only if a failure is not the waived one."""
    if rc == 1 and receipts and all(harness_ok(r) for r in receipts):
        return 0
    return rc


# --- state: target/draft state at prompt lengths 2047/2048/2049 ----------------------------
state_dir = os.path.join(OUT, "state")
paths, cases, complete = {}, [], os.path.isfile(os.path.join(state_dir, "cases.json"))
raw_rc = rc_of(os.path.join(state_dir, "run"))
inputs = load(os.path.join(state_dir, "cases.json")) if complete else []
complete = complete and artifact(paths, os.path.join(state_dir, "out", "summary.json"))
for index, request in enumerate(inputs):
    case_path = os.path.join(state_dir, "out", f"case-{index:04d}.json")
    if not artifact(paths, case_path):
        complete = False
        continue
    cases.append(boundary_receipt(case_path, request["prompt_tokens"]))
expected = sum(2 * (-(-c["prompt_tokens"] // c["chunk_rows"]) + 1) for c in inputs)
observed = sum(c["boundaries_observed"] for c in cases)
equal = complete and len(cases) == len(inputs) > 0 and all(
    harness_ok(c) and c["hash_equal"] and c["prompt_tokens"] == c["expected_prompt_tokens"] for c in cases)
emit("state", "bf16", {"equal": equal, "boundaries_expected": expected, "boundaries_observed": observed},
     [boundary_rc(raw_rc, cases)], complete, sum(c["body_dispatches"] for c in cases),
     {"scenario": "qwen-prefill-boundary-check, default stack, BF16 KV, graphs auto, MTP4, "
                  "fresh and retained_fused at 2047/2048/2049 prompt tokens; run vs skip head policy",
      "process_exit": raw_rc, "cases": cases, "artifacts": paths})

# --- sanitizers: the 2049-token boundary case under each compute-sanitizer tool -----------
def racecheck_union_row():
    """racecheck = union of per-family runs (inputs/racecheck-full.sh). Families cover every default-stack kernel."""
    fdir = os.environ.get("RACECHECK_FULL_DIR") or os.path.join(OUT, "san", "racecheck-families")
    def tag(entry):
        p = entry.split(":")
        return f"{p[0]}-s{p[1]}-c{p[2]}" if len(p) == 3 else (f"{p[0]}-c{p[1]}" if len(p) == 2 else entry)
    families = [tag(l.strip()) for l in open(os.path.join(RT_INPUTS, "racecheck-families-bf16.txt")) if l.strip()]
    paths, receipts, errors, found, complete, coverage = {}, [], 0, [], True, {}
    for fam in families:
        log, case = os.path.join(fdir, fam + ".log"), os.path.join(fdir, "out-" + fam, "case-0000.json")
        ok = artifact(paths, log) and artifact(paths, case)
        receipt = boundary_receipt(case, 2049) if ok else None
        text = open(log, errors="replace").read() if os.path.isfile(log) else ""
        m = re.findall(SUMMARY["racecheck"], text)
        found += [tuple(int(x.replace(",", "")) for x in t) for t in m]
        errors = max([errors] + [sum(int(x.replace(",", "")) for x in t) for t in m])
        covp = os.path.join(fdir, fam + ".coverage")
        cov = dict((l.split()[0], int(l.split()[1])) for l in open(covp) if l.strip()) if os.path.isfile(covp) else {}
        coverage[fam] = cov
        artifact(paths, covp)
        complete &= ok and receipt is not None and bool(m) and bool(cov) and os.path.isfile(os.path.join(fdir, fam + ".done"))
        if receipt: receipts.append(receipt)
    summary = complete and len(receipts) == len(families) and all(harness_ok(r) for r in receipts)
    raw_rc = rc_of(os.path.join(OUT, "san", "racecheck"))
    emit("racecheck", "bf16", {"errors": errors, "completion_summary": summary}, [raw_rc], complete,
         sum(r["body_dispatches"] for r in receipts),
         {"scenario": "compute-sanitizer --tool racecheck, one run per kernel family (inputs/racecheck-families-bf16.txt, "
                      "covering every shared-memory kernel this case launches, from nsys), each filtered with --kernel-name kns=<family>, on "
                      "qwen-prefill-boundary-check, default stack, BF16 KV, graphs auto, fresh, depth 4, 2049 tokens, "
                      "16 outputs; the row is the union and requires every family clean",
          "families": families, "instrumented_launches": coverage, "summaries": found, "artifacts": paths})


SUMMARY = {"memcheck": r"ERROR SUMMARY:\s*([0-9,]+) error", "synccheck": r"ERROR SUMMARY:\s*([0-9,]+) error",
           "racecheck": r"RACECHECK SUMMARY:\s*([0-9,]+) hazards displayed \(([0-9,]+) errors, ([0-9,]+) warnings\)"}
for tool in ("memcheck", "synccheck", "racecheck"):
    if tool == "racecheck":
        racecheck_union_row(); continue
    stem = os.path.join(OUT, "san", tool)
    paths, raw_rc = {}, rc_of(stem)
    complete = artifact(paths, stem + ".log") and artifact(paths, os.path.join(stem, "summary.json"))
    case_path = os.path.join(stem, "case-0000.json")
    receipt = boundary_receipt(case_path, 2049) if artifact(paths, case_path) else None
    complete = complete and receipt is not None
    text = open(stem + ".log", errors="replace").read() if os.path.isfile(stem + ".log") else ""
    found = [tuple(int(x.replace(",", "")) for x in m) if isinstance(m, tuple) else (int(m.replace(",", "")),)
             for m in re.findall(SUMMARY[tool], text)]
    # Any nonzero error/hazard/warning summary anywhere counts (run-qualification.sh:332-341).
    errors = max((sum(f) for f in found), default=0)
    if tool == "racecheck":
        errors = max(errors, max((int(m.replace(",", "")) for m in re.findall(r"ERROR SUMMARY:\s*([0-9,]+) error", text)), default=0))
    # User decision 2026-10-31: memcheck gates on its own error count; a memcheck-only Run/Skip state
    # byte drift (gdn-repro2-20261031) is not a failure there. synccheck/racecheck keep strict identity.
    drift_ok = (tool == "memcheck" and receipt is not None and
                re.fullmatch(r"(target|draft)/[A-Za-z0-9_.]+: first mismatch byte \d+: \d+ != \d+",
                             receipt.get("harness_error") or "") is not None)
    summary = bool(found) and receipt is not None and (harness_ok(receipt) or drift_ok)
    rcs = [0 if (drift_ok and raw_rc == 1) else boundary_rc(raw_rc, [receipt] if receipt else [])]
    emit(tool, "bf16", {"errors": errors, "completion_summary": summary}, rcs, complete,
         receipt["body_dispatches"] if receipt else 0,
         {"scenario": f"compute-sanitizer --tool {tool} on qwen-prefill-boundary-check, default stack, "
                      "BF16 KV, graphs auto, fresh, depth 4, 2049 prompt tokens, 16 outputs"
                      + (" (racecheck filtered with --kernel-name kns=..., see san/racecheck.filter)" if tool == "racecheck" else ""),
          "process_exit": raw_rc, "summaries": found, "case": receipt, "artifacts": paths})

assert len(rows) == 8 and len({r["receipt_id"] for r in rows}) == 8
with open(os.path.join(OUT, "quality-rows.json"), "w") as f:
    json.dump(rows, f, indent=1)
for r in rows:
    ev = r["evidence"]
    brief = {k: v for k, v in ev.items() if k not in ("token_ids", "control_token_ids")}
    print(f"ROW {r['receipt_id']} completed={r['completed']} exit={r['exit_code']} "
          f"dispatch={r['dispatch_count']} {json.dumps(brief)}")
print(f"QUALITY_ROWS_BUILT {len(rows)} -> {os.path.join(OUT, 'quality-rows.json')}")
