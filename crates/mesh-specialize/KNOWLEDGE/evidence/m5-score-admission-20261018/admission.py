# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: imported by python3 -B verify.py; never executes original scripts.
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import struct


class EvidenceError(Exception):
    pass


def require(condition: bool, label: str) -> None:
    if not condition:
        raise EvidenceError(label)


def load(path: Path):
    return json.loads(path.read_bytes())


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_scores(root: Path, side: str) -> None:
    original = root / "originals"
    manifest = load(original / side / "manifest.json")
    invocation = load(original / f"{side}.invocation.json")
    corpus = load(original / "slice.json")
    binding = load(original / "slice.binding.json")
    require(len(corpus["streams"]) == 1, "slice stream count")
    tokens = corpus["streams"][0]["tokens"]
    require(len(tokens) == 512 and all(type(t) is int and 0 <= t < 248320 for t in tokens), "slice tokens")
    token_hash = digest(struct.pack("<512I", *tokens))
    require(token_hash == binding["slice_le_u32_sha256"], "slice hash")
    require(manifest["execution"] == "stream" and manifest["forward_rows"] == 1, "execution/forward rows")
    require(manifest["context_tokens"] == 512 and manifest["stride_tokens"] == 256, "context/stride")
    require(manifest["corpus_id"] == corpus["corpus_id"], "corpus id")
    require(manifest["all_passed"] is True and manifest["scorer_checks_passed"] is True, "scorer flags")
    require(manifest["all_passed_scope"] == "scorer_checks_only", "scorer-only scope")
    require(manifest["model_quality_passed"] is None and manifest["quality_gate_status"] == "NOT RUN", "quality flags")
    require(invocation["control_quality_qualified"] is False, "unqualified control")
    require(manifest["environment"] == invocation["selectors"], "actual environment")
    common = dict(EXECUTION="stream", KV_DTYPE="bf16", SCORE_LOGITS_HASH="on", SCORE_FORWARD_ROWS="1",
                  DECODE_GRAPH="off", VERIFY_GRAPH="off")
    baseline = dict(SCORE_MODE="decode", FP8_PROFILE="exact", FP8_DECODE_SCHEDULE="vector16",
        FP8_QUANTIZE_SCHEDULE="baseline", FP8_RESIDUAL_SCHEDULE="separate", FP8_SWIGLU_PREFILL_SCHEDULE="split",
        NVFP4_PROFILE="baseline", NVFP4_DECODE_SCHEDULE="prmt", NVFP4_PREFILL_SCHEDULE="wide",
        NVFP4_SWIGLU_SCHEDULE="separate", NVFP4_SWIGLU_PREFILL_SCHEDULE="split",
        NVFP4_LINEAR_ADD_PREFILL_SCHEDULE="split", NVFP4_DOWN_DECODE="off", ATTENTION_PROFILE="staged-fp64",
        STAGED_FP64_SCHEDULE="serial-v1", PROMPT_ATTENTION="baseline", GDN_DECODE_SCHEDULE="baseline",
        GDN_PREFILL_SCHEDULE="recurrent", GDN_FUSION_SCHEDULE="separate", GDN_GATING_SCHEDULE="split",
        GDN_CONV_PREFILL_SCHEDULE="split", GDN_NORM_PREFILL_SCHEDULE="split", GATED_RMSNORM="off",
        AB_SCHEDULE="baseline", DECODE_SILU="repo", NORM_KERNEL="legacy", HEAD_SCHEDULE="gemv", VERIFY_SCHEDULE="baseline")
    selectors = baseline if side == "baseline" else dict(SCORE_MODE="verify")
    require(invocation["selectors"] == {"MESH_SPECIALIZE_" + key: value for key, value in (common | selectors).items()}, "selectors")
    require(invocation["CUDA_VISIBLE_DEVICES"] == "0" and invocation["timeout_seconds"] == 900, "device/timeout")
    argv = invocation["argv"]
    remote = "/home/ndizazzo/dev/mesh/worktrees/m5-admission-20261018.0v2KtJ"
    build = "/home/ndizazzo/dev/mesh/worktrees/n5-verify-recovery-20261018.1OOgEk"
    model = "/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer"
    require(argv == [build + "/bundle/xtask", "specialize", "qwen-model-score", "--artifact", model,
                    "--streams", remote + "/slice.json", "--context", "512", "--stride", "256", "--ptx",
                    build + "/bundle/probes.ptx", "--device", "0", "--output", remote + "/" + side], "argv")
    inputs = load(original / "inputs.before.json")
    require(manifest["artifact_sha256"] == inputs[model] and manifest["ptx_sha256"] == inputs[argv[12]], "artifact/PTX binding")
    require(manifest["full_logit_hash"]["enabled"] is True, "recorded full-logit hash enabled only")
    fmt = manifest["record_format"]
    require(fmt["record_bytes"] == 524 and fmt["byte_order"] == "little-endian", "record layout")
    require(fmt["fields"] == [dict(name=name, type=kind, count=count) for name, kind, count in
        [("target_id", "u32", 1), ("target_logprob", "f32", 1), ("logsumexp", "f32", 1),
         ("top_ids", "u32", 64), ("top_logprobs", "f32", 64)]], "record fields")
    require(len(manifest["streams"]) == 1 and len(manifest["domains"]) == 1, "report stream/domain count")
    stream = manifest["streams"][0]
    require(stream["id"] == "wikitext-00" and stream["domain"] == binding["domain"], "stream identity")
    require(stream["input_tokens"] == 512 and stream["record_count"] == 511 and stream["unscored_tokens"] == 1, "record count")
    require(stream["input_tokens_sha256"] == token_hash, "stream token binding")
    require(re.fullmatch(r"[0-9a-f]{64}", stream["full_logits_sha256"]) is not None, "recorded hash syntax only")
    require(stream["records"] == "wikitext-00.scores.bin", "record path")
    require(len(stream["windows"]) == 1, "window count")
    window = stream["windows"][0]
    require([window[key] for key in ("index", "input_begin", "input_end", "target_begin", "target_end", "first_target")] == [0, 0, 512, 1, 512, 1], "window extent")
    for key, extent in (("prefill_context_rows", (0, 1)), ("prefill_scored_input_rows", (0, 1)),
                        ("decode_input_rows", (1, 511)), ("decode_scored_hidden_rows", (1, 511))):
        require(window[key] == dict(begin=extent[0], end=extent[1]), key)
    raw = (original / side / stream["records"]).read_bytes()
    require(len(raw) == 267764, "raw extent")
    total = 0.0
    for index, record in enumerate(struct.iter_unpack("<Iff64I64f", raw)):
        require(record[0] == tokens[index + 1], "raw target")
        require(all(0 <= token < 248320 for token in record[3:67]), "top ids")
        require(all(math.isfinite(value) for value in (*record[1:3], *record[67:])), "raw finiteness")
        total += record[1]
    for aggregate in (window, stream, manifest["domains"][0], manifest["overall"]):
        require(aggregate["scored_tokens"] == 511 and aggregate["total_nll"] == -total
                and aggregate["mean_nll"] == -total / 511, "raw aggregate sum")
    forward = manifest["stream_forward"]
    require(forward["kv_dtype"] == "bf16" and forward["decode_graph"]["mode"] == "off"
            and forward["verify_graph"]["mode"] == "off", "eager bf16")
    schedule = forward["verify_schedule"]
    require(schedule["fallback_in_range"] == 0 and all(value == 0 for value in schedule["selected_fp8_simt"].values()), "fallback/SIMT counts")
    candidate = side == "candidate"
    mode = "verify" if candidate else "decode"
    require(manifest["score_mode"] == mode and stream["score_mode"] == mode, "score mode")
    require(manifest["verify_chunk_rows"] == (5 if candidate else None), "verify rows")
    expected_profiles = (["native-fp8-prefill-v1", "nvfp4-tiled128-prefill-integer-decode-v1", "bf16-split-decode-fp32-exact-prefill-v1"]
        if candidate else ["exact-a8-v1", "nvfp4-native-prefill-integer-decode-v1", "bf16-staged-fp64-exact-order-v1"])
    require([manifest["profiles"][key] for key in ("fp8", "nvfp4", "attention")] == expected_profiles, "profiles")
    for key, count in (("selected_fp8_w16s1", 1632), ("selected_fp8_w8s2", 7344),
                       ("selected_nvfp4_down", 5712), ("selected_nvfp4_swiglu", 5712)):
        require(schedule[key] == (count if candidate else 0), key)
    require(schedule["fp8_pair"]["launches"] == (7344 if candidate else 0), "pair count")
    require(schedule["requested"] == ("ninfer" if candidate else "baseline"), "verify schedule")
    require(forward["verify_logits_enabled"] is candidate, "verify logits")
    require(forward["max_rows"] == (5 if candidate else 1), "max rows")
    require(forward["gdn_fusion_schedule"]["selected_norm_gating"] == (48 if candidate else 0), "gdn counter")
    require(forward["ab_schedule"] == ("paired-fp64" if candidate else "baseline"), "AB schedule")
    require(forward["head_schedule"]["selected_mma"] == (103 if candidate else 0), "head counter")
    require(forward["fp8_decode_schedule"]["selected_vector16"] == (0 if candidate else 119063), "vector16 counter")
    require(forward["fp8_decode_schedule"]["selected_a16"] == (64 if candidate else 0), "a16 counter")
    require(forward["nvfp4_down_decode"]["selected_a16_add"] == (56 if candidate else 0), "down counter")
    require(forward["nvfp4_swiglu_schedule"]["selected_a16"] == (56 if candidate else 0), "swiglu counter")
    require(forward["fp8_residual_schedule"]["selected_fused"] == (72 if candidate else 0), "residual counter")
    checked = load(original / f"{side}.check.json")
    require(checked["records_sha256"] == digest(raw) and checked["records"] == 511
            and checked["record_bytes"] == len(raw), "original checker raw binding")
    require(checked["actual_host_dispatch"] == forward, "original checker dispatch")
    require(checked["planner"] == dict(prefill_targets=1, remaining_targets=510,
            full_m5_forwards=102 if candidate else 0, m1_forwards=1 if candidate else 511, tails=0), "planner")
    for kind in ("command", "check"):
        require(load(original / f"{side}.{kind}.exit.json") == {"exit": 0}, "raw/check exits")


def check_lifecycle(root: Path) -> None:
    """Check recorded restoration and final audit, not pre-restoration group absence."""
    original = root / "originals"
    result = load(original / "result.json")
    require(result == dict(admission_status="ADMITTED", baseline="ADMITTED", candidate="ADMITTED",
        control_quality_qualified=False, graph_qualification=False, model_quality_status="NOTRUN",
        native_qualification=False, performance_qualification=False, recorded_qualification=False,
        safety_qualification=False), "admission-only result flags")
    for name in ("observer.exit", "cleanup.exit", "seal.exit", "unit.stop.exit"):
        require((original / name).read_bytes() == b"0\n", name)
    require(load(original / "orchestration.exit.json") == {"exit": 0}, "orchestration exit")
    require(load(original / "cleanup.exit.json") == dict(exit=0, health_http=200,
        originals_unchanged=True, services_exact=True), "cleanup receipt")
    for name in ("health.before", "health.after.02"):
        require(load(original / f"{name}.json") == dict(exit=0, http_code="200", stderr=""), "health 200")
    audit = load(original / "final-audit.json")
    require(audit["exit"] == 0 and audit["unit"] == "ActiveState=inactive\nSubState=dead\n", "unit inactive")
    require(audit["observer_closed"] is True and audit["owned_processes_absent"] is True,
            "post-restoration leader-PID absence receipt")
    require(audit["final_health_http"] == 200 and audit["source_files_matched"] == 898, "final health/sources")
    require(audit["full_logits_independently_recomputed"] is False and audit["diagnostic_only"] is True, "audit limits")
    before, after = (load(original / f"services.{phase}.json") for phase in ("before", "after"))
    require(set(before) == set(after) == {"battlecity-comfy.service", "ninfer-qwen38.service"}, "service set")
    for name in before:
        require(all(before[name][key] == after[name][key] for key in ("Id", "ActiveState", "SubState", "FragmentPath")), "restored service states")
    require(load(original / "inputs.before.json") == load(original / "inputs.after.json"), "input equality")
    require((original / "observer.completed").read_bytes() == b"", "observer complete")
