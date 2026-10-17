# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 compare-eager-replay.py NEW_ROOT
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
original = Path("/home/ndizazzo/dev/mesh/worktrees/target-recovery-20261017.r2ZjmM")
before = json.loads((root / "original-before.json").read_text())
after = {name: hashlib.sha256((original / name).read_bytes()).hexdigest() for name in before}
(root / "original-after.json").write_text(json.dumps(after, indent=2) + "\n")
assert before == after
old = json.loads((original / "depth1-auto.json").read_text())
new = json.loads((root / "depth1-off.json").read_text())
old_invocation = json.loads((original / "depth1-auto.invocation.json").read_text())
new_invocation = json.loads((root / "depth1-off.invocation.json").read_text())
env_delta = {key: {"original": old_invocation["env"].get(key), "eager": new_invocation["env"].get(key)}
             for key in old_invocation["env"].keys() | new_invocation["env"].keys()
             if old_invocation["env"].get(key) != new_invocation["env"].get(key)}
assert set(env_delta) == {"MESH_SPECIALIZE_DECODE_GRAPH", "MESH_SPECIALIZE_VERIFY_GRAPH"}
assert old_invocation["argv"][:-1] == new_invocation["argv"][:-1]
assert old_invocation["cwd"] == new_invocation["cwd"]
assert old_invocation["derived_capacity"] == new_invocation["derived_capacity"] == 108
assert len(new["cases"]) == 2
for key in ["decode_graph", "verify_graph"]:
    assert new["stream_forward"][key]["mode"] == "off"
comparisons = []
for accepted in range(2):
    prior = old["cases"][accepted]
    current = new["cases"][accepted]
    assert prior["accepted"] == current["accepted"] == accepted
    arrays = {}
    for label, left, right in [("replay", prior["mismatched_regions"], current["mismatched_regions"]),
                               ("fold", prior["fold"]["mismatched_regions"], current["fold"]["mismatched_regions"])]:
        arrays[label] = {"original": left, "eager": right, "exact_array_equal": left == right,
                         "added": [name for name in right if name not in left],
                         "removed": [name for name in left if name not in right]}
    comparisons.append({"accepted": accepted, "original_case": prior, "eager_case": current,
                        "changed_fields": [key for key in prior.keys() | current.keys() if prior.get(key) != current.get(key)],
                        "region_arrays": arrays})
result = {"status": "PASS" if new["all_passed"] is True else "FAIL", "environment_delta": env_delta,
          "original_42_files_and_manifest_unchanged": before == after,
          "original_report_sha256": hashlib.sha256((original / "depth1-auto.json").read_bytes()).hexdigest(),
          "eager_report_sha256": hashlib.sha256((root / "depth1-off.json").read_bytes()).hexdigest(),
          "original_pending_token": old["pending_token"], "eager_pending_token": new["pending_token"],
          "original_reference_greedy": old["reference_greedy"], "eager_reference_greedy": new["reference_greedy"],
          "actual_decode_graph": new["stream_forward"]["decode_graph"],
          "actual_verify_graph": new["stream_forward"]["verify_graph"], "cases": comparisons,
          "state_hash_comparison": "Unavailable: production reports contain equality checks and mismatch names, not per-region hashes",
          "graph_execution_necessary_for_this_reproduction": new["all_passed"] is True,
          "root_cause_claim": False, "native_mtp_admitted": False, "timing_claim": False}
(root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))
for item in comparisons:
    print("accepted", item["accepted"], "changed_fields", item["changed_fields"])
    for label, arrays in item["region_arrays"].items():
        print(label, "original", len(arrays["original"]), "eager", len(arrays["eager"]), "exact_array_equal", arrays["exact_array_equal"])
