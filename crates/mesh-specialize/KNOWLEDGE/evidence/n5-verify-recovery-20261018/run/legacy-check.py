# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 check.py REPORT DEPTH PROMPT_JSON
import hashlib
import json
from pathlib import Path
import sys

report_path = Path(sys.argv[1])
depth = int(sys.argv[2])
prompt = json.loads(Path(sys.argv[3]).read_text())
report = json.loads(report_path.read_text())
errors: list[str] = []
checks = {
    "schema_version": 1,
    "kind": "stream-native-mtp-verify-check",
    "depth": depth,
    "verify_rows": depth + 1,
    "prompt_tokens": len(prompt),
    "prompt_token_ids": prompt,
    "kv_dtype": "bf16",
    "all_passed": True,
    "native_mtp_admitted": False,
    "timing_claim": False,
    "replay_token_mismatch": 0,
    "ptx_sha256": "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e",
}
for key, expected in checks.items():
    actual = report.get(key)
    if type(actual) is not type(expected) or actual != expected:
        errors.append(f"{key}: expected {expected!r}, got {actual!r}")
cases = report.get("cases")
assert type(cases) is list, "missing cases array"
if len(cases) != depth + 1:
    errors.append(f"cases length {len(cases)} != {depth + 1}")
for accepted, case in enumerate(cases):
    prefix = f"accepted={accepted}"
    expected_past = len(prompt) + accepted + 1
    for key, expected in {
        "accepted": accepted,
        "candidate_past": expected_past,
        "reference_past": expected_past,
        "verify_past": len(prompt) + depth + 1,
        "replay_token_mismatches": 0,
        "mismatched_regions": [],
        "per_row_tokens_equal": [True] * (accepted + 1),
        "verify_row_token_equal": True,
        "gdn_restore_equal": True,
        "gdn_state_bytes_equal": True,
        "kv_committed_bytes_equal": True,
        "other_state_bytes_equal": True,
        "cursor_equal": True,
        "passed": True,
    }.items():
        actual = case.get(key)
        if type(actual) is not type(expected) or actual != expected:
            errors.append(f"{prefix}.{key}: got {actual!r}")
    for section, expected_values in {
        "hidden_export": {"dtype": "bf16", "all_rows_equal": True,
                          "accepted_row_equal": True, "passed": True},
        "fold": {"rows": accepted + 1, "gdn_state_bytes_equal": True,
                 "kv_committed_bytes_equal": True, "other_state_bytes_equal": True,
                 "mismatched_regions": [], "cursor_equal": True,
                 "verify_rows_equal_fresh_tokens": True, "passed": True},
    }.items():
        values = case.get(section)
        if type(values) is not dict:
            errors.append(f"{prefix}.{section}: missing object")
            continue
        for key, expected in expected_values.items():
            actual = values.get(key)
            if type(actual) is not type(expected) or actual != expected:
                errors.append(f"{prefix}.{section}.{key}: got {actual!r}")
    hidden_shape = case.get("hidden_export", {}).get("shape")
    if type(hidden_shape) is not list or len(hidden_shape) != 2 or hidden_shape[0] != depth + 1 or hidden_shape[1] <= 0:
        errors.append(f"{prefix}.hidden_export.shape: {hidden_shape!r}")
    reference = case.get("reference_tokens")
    if type(reference) is not list or len(reference) != accepted + 1 or case.get("replay_tokens") != reference:
        errors.append(f"{prefix}.replay_tokens differ from reference")
    verify = case.get("verify_tokens")
    if type(verify) is not list or len(verify) != depth + 1 or verify[:accepted + 1] != reference:
        errors.append(f"{prefix}.verify_tokens differ from reference prefix")
stream = report.get("stream_forward", {})
for key in ["decode_graph", "verify_graph"]:
    if type(stream.get(key)) is not dict:
        errors.append(f"stream_forward.{key}: missing actual graph report")
print(json.dumps({"passed": not errors, "errors": errors,
                  "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                  "actual_decode_graph": stream.get("decode_graph"),
                  "actual_verify_graph": stream.get("verify_graph"),
                  "native_mtp_admitted": False, "timing_claim": False}, indent=2))
sys.exit(1 if errors else 0)
