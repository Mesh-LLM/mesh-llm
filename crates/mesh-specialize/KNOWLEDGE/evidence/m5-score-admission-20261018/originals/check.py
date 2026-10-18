# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 m5-admission-check.py ROOT SIDE
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys


def main() -> None:
    root = Path(sys.argv[1])
    side = sys.argv[2]
    manifest = json.loads((root / side / "manifest.json").read_text())
    invocation = json.loads((root / f"{side}.invocation.json").read_text())
    corpus = json.loads((root / "slice.json").read_text())
    expected = corpus["streams"][0]
    binding = json.loads((root / "inputs.before.json").read_text())
    assert manifest["artifact_sha256"] == binding[invocation["argv"][4]]
    assert manifest["ptx_sha256"] == binding[invocation["argv"][12]]
    assert manifest["execution"] == "stream"
    assert manifest["all_passed"] is True
    assert manifest["scorer_checks_passed"] is True
    assert manifest["all_passed_scope"] == "scorer_checks_only"
    assert manifest["model_quality_passed"] is None
    assert manifest["quality_gate_status"] == "NOT RUN"
    assert manifest["environment"] == invocation["selectors"]
    assert manifest["corpus_id"] == corpus["corpus_id"]
    assert manifest["context_tokens"] == 512 and manifest["stride_tokens"] == 256
    assert manifest["forward_rows"] == 1
    assert manifest["full_logit_hash"]["enabled"] is True
    assert manifest["record_format"]["record_bytes"] == 524
    assert len(manifest["streams"]) == 1
    stream = manifest["streams"][0]
    assert stream["id"] == expected["id"] and stream["domain"] == expected["domain"]
    assert stream["input_tokens"] == 512
    assert stream["record_count"] == 511 and stream["scored_tokens"] == 511
    token_hash = hashlib.sha256(struct.pack("<512I", *expected["tokens"])).hexdigest()
    assert stream["input_tokens_sha256"] == token_hash
    assert re.fullmatch("[0-9a-f]{64}", stream["full_logits_sha256"])
    assert len(stream["windows"]) == 1
    window = stream["windows"][0]
    assert [window[key] for key in ("input_begin", "input_end", "target_begin", "target_end")] == [0, 512, 1, 512]
    assert window["prefill_context_rows"] == {"begin": 0, "end": 1}
    assert window["prefill_scored_input_rows"] == {"begin": 0, "end": 1}
    assert window["decode_input_rows"] == {"begin": 1, "end": 511}
    records = (root / side / stream["records"]).read_bytes()
    assert len(records) == 267764
    total_logprob = 0.0
    for index, record in enumerate(struct.iter_unpack("<Iff64I64f", records)):
        assert record[0] == expected["tokens"][index + 1]
        assert 0 <= record[0] < 248320
        assert all(0 <= token < 248320 for token in record[3:67])
        assert all(math.isfinite(number) for number in (*record[1:3], *record[67:]))
        total_logprob += record[1]
    total_nll = -total_logprob
    for aggregate in (window, stream, manifest["domains"][0], manifest["overall"]):
        assert aggregate["scored_tokens"] == 511
        assert aggregate["total_nll"] == total_nll, (aggregate["total_nll"], total_nll)
        assert aggregate["mean_nll"] == total_nll / 511
    forward = manifest["stream_forward"]
    assert forward["kv_dtype"] == "bf16"
    assert forward["decode_graph"]["mode"] == "off"
    assert forward["verify_graph"]["mode"] == "off"
    verify = forward["verify_schedule"]
    match side:
        case "baseline":
            assert manifest["score_mode"] == "decode"
            assert manifest["verify_chunk_rows"] is None
            assert manifest["profiles"]["fp8"] == "exact-a8-v1"
            assert manifest["profiles"]["nvfp4"] == "nvfp4-native-prefill-integer-decode-v1"
            assert manifest["profiles"]["attention"] == "bf16-staged-fp64-exact-order-v1"
            assert forward["fp8_decode_schedule"]["requested"] == "vector16"
            assert forward["fp8_decode_schedule"]["selected_vector16"] > 0
            assert forward["fp8_decode_schedule"]["selected_a16"] == 0
            assert forward["nvfp4_down_decode"]["selected_a16_add"] == 0
            assert forward["nvfp4_swiglu_schedule"]["selected_a16"] == 0
            assert forward["fp8_residual_schedule"]["requested"] == "separate"
            assert forward["fp8_residual_schedule"]["selected_fused"] == 0
            assert forward["ab_schedule"] == "baseline" and forward["paired_ab"] is None
            assert forward["head_schedule"]["requested"] == "gemv"
            assert forward["head_schedule"]["selected_mma"] == 0
            assert forward["gdn_fusion_schedule"]["selected_norm_gating"] == 0
            assert forward["gdn_fusion_schedule"]["selected_conv"] == 0
            assert verify["requested"] == "baseline"
            assert all(verify[key] == 0 for key in ("selected_fp8_w16s1", "selected_fp8_w8s2", "selected_nvfp4_down", "selected_nvfp4_swiglu"))
        case "candidate":
            assert manifest["score_mode"] == "verify" and manifest["verify_chunk_rows"] == 5
            assert manifest["profiles"]["fp8"] == "native-fp8-prefill-v1"
            assert manifest["profiles"]["nvfp4"] == "nvfp4-tiled128-prefill-integer-decode-v1"
            assert manifest["profiles"]["attention"] == "bf16-split-decode-fp32-exact-prefill-v1"
            assert verify["requested"] == "ninfer"
            assert verify["fp8_pair"]["kernel"] == "fp8_a16_small_t_w16s1_pair"
            assert verify["fp8_pair"]["launches"] > 0
            assert all(verify[key] > 0 for key in ("selected_fp8_w16s1", "selected_fp8_w8s2", "selected_nvfp4_down", "selected_nvfp4_swiglu"))
            assert set(("fp8_a16_small_t_w16s1", "fp8_a16_small_t_w8s2", "nvfp4_a16_small_t_w4s2", "nvfp4_swiglu_small_t_w8s2")).issubset(verify["kernels"])
            assert all(value == 0 for value in verify["selected_fp8_simt"].values())
            assert forward["verify_logits_enabled"] is True
            assert forward["gdn_fusion_schedule"]["selected_norm_gating"] == 48
        case _:
            raise AssertionError(side)
    result = {
        "admission_status": "ADMITTED",
        "records": 511,
        "record_bytes": len(records),
        "records_sha256": hashlib.sha256(records).hexdigest(),
        "slice_le_u32_sha256": token_hash,
        "full_logits_sha256": stream["full_logits_sha256"],
        "full_logits_hash_check": "enabled and source-bound report digest; raw full-logit preimage is not emitted",
        "total_nll_from_stored_fp32": total_nll,
        "profiles": manifest["profiles"],
        "actual_host_dispatch": forward,
        "planner": {"prefill_targets": 1, "remaining_targets": 510, "full_m5_forwards": 102 if side == "candidate" else 0, "m1_forwards": 511 if side == "baseline" else 1, "tails": 0},
        "dispatch_scope": "source-bound host enqueue selections in successful eager scoring, not independent CUDA tracing",
    }
    (root / f"{side}.check.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
