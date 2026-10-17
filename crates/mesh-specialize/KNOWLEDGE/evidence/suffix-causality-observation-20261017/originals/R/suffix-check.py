# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B suffix-check.py REPORT. CPU-only, standard library.
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parent
ERRORS: list[str] = []
ARRAYS = {}
COMPARISONS = {}

def require(condition: bool, label: str) -> None:
    if not condition:
        ERRORS.append(label)

def digest(data: bytes):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}

def decode(raw, specification: tuple[int, int], label: str) -> bytes:
    extent, width = specification
    binary = bytes.fromhex(raw["little_endian_hex"])
    require(len(binary) == extent and {key: raw[key] for key in ["bytes", "sha256"]} == digest(binary), label + " extent/digest")
    mask = 0x7f80 if width == 2 else 0x7f800000
    nonfinite = sum(word & mask == mask for (word,) in struct.iter_unpack("<H" if width == 2 else "<I", binary))
    require(nonfinite == 0, label + " finiteness")
    ARRAYS[label] = {**digest(binary), "word_bytes": width, "nonfinite": nonfinite}
    return binary

def comparison(label: str, operands: tuple[bytes, bytes], width: int) -> bool:
    left, right = operands
    require(len(left) == len(right), label + " equal extents")
    mismatches = [index for index in range(0, min(len(left), len(right)), width) if left[index:index+width] != right[index:index+width]]
    first = mismatches[0] if mismatches else None
    COMPARISONS[label] = {"equal": left == right, "left": digest(left), "right": digest(right), "mismatched_words": len(mismatches), "mismatched_bytes": sum(a != b for a,b in zip(left,right)), "first_word": None if first is None else first//width, "first_left_hex": None if first is None else left[first:first+width].hex(), "first_right_hex": None if first is None else right[first:first+width].hex()}
    return left == right

def fixture(raw, label: str):
    specs = {"Q_fp32": (16384,4), "K_fp32": (16384,4), "conv_QKV_bf16_stride10240": (40960,2), "beta_bf16": (192,2), "decay_fp32": (384,4), "S0_fp32": (3145728,4), "H0_bf16": (61440,2), "B_postprep_history_bf16": (61440,2)}
    require(set(raw) == set(specs), label + " fixture keys")
    decoded = {name: decode(raw[name], spec, label+"."+name) for name,spec in specs.items()}
    require(decoded["H0_bf16"][40960:] == decoded["B_postprep_history_bf16"][:20480], label + " old2 preparation")
    return decoded

def results(raw, label: str):
    decoded = {}
    for name, rows in [("M2",2),("O1",1),("M1_then_M1",2),("recorded_M2",2)]:
        decoded[name] = {key:decode(raw[name][key],spec,label+"."+name+"."+key) for key,spec in {"state_fp32":(3145728,4),"output_bf16":(rows*12288,2),"output_fp32":(rows*24576,4)}.items()}
    for name,spec in [("recorded_prestate_fp32",(3145728,4)),("recorded_delta_fp32",(49152,4))]:
        decoded[name] = decode(raw[name],spec,label+"."+name)
    require(len(raw["fold_prefixes"]) == 2,label+" fold count")
    decoded["fold_prefixes"] = [{key:decode(fold[key],spec,label+f".prefix{index+1}."+key) for key,spec in {"state_fp32":(3145728,4),"history_bf16":(61440,2)}.items()} for index,fold in enumerate(raw["fold_prefixes"])]
    return decoded

def closure(data, decoded, actual):
    partition = decoded["M2"] == decoded["M1_then_M1"] and all(decoded["O1"][key] == decoded["M2"][key][:size] for key,size in [("output_bf16",12288),("output_fp32",24576)])
    record = decoded["M2"] == decoded["recorded_M2"] and decoded["recorded_prestate_fp32"] == data["S0_fp32"]
    folds = [fold["state_fp32"] == decoded["O1" if index==0 else "M2"]["state_fp32"] and fold["history_bf16"] == data["H0_bf16"][(index+1)*20480:] + data["B_postprep_history_bf16"][20480:(index+2)*20480] for index,fold in enumerate(decoded["fold_prefixes"])]
    failures = [name for valid,name in [(partition,"ordinary-partition"),(record,"record-only"),(all(folds),"fold-only")] if not valid]
    expected = {"status":"FAIL" if failures else "PASS","failures":failures,"ordinary_partition_equal":partition,"record_equal":record,"fold_prefix_equal":folds}
    require(all(actual[key] == value for key,value in expected.items()), "closure classification " + str(expected))
    return expected

def main() -> int:
    report = json.loads(Path(sys.argv[1]).read_text())
    prior = json.loads((ROOT.parent/"normalization-observation-20261017.5rdDoQ/depth1-off.json").read_text())
    data = report["layer00_diagnostic"]["report"]
    recurrence = data["recurrence_operands"]["report"]
    suffix = recurrence["suffix_causality_control"]
    require(suffix["status"] in ["PASS","FAIL"],"suffix valid status")
    if suffix["status"] == "INVALID":
        (ROOT/"independent-observation.json").write_text(json.dumps({"status":"INVALID","report":suffix},indent=2)+"\n")
        return 2
    del recurrence["suffix_causality_control"]
    preserved = report == prior
    (ROOT/"full-strict-comparisons.json").write_text(json.dumps({"full_prior_report_equal_except_new_suffix":preserved,"full_cases_equal":report["cases"] == prior["cases"],"original_cases":prior["cases"],"current_cases":report["cases"]},indent=2)+"\n")
    require(preserved,"entire prior strict/layer00/normalization/recurrence/same-operand report unchanged")
    require(report["all_passed"] is False,"strict all_passed remains false")
    require(all(report[key] is False for key in ["native_mtp_admitted","timing_claim","source_arithmetic_qualified"]),"no admission/timing/quality claims")
    invocation = json.loads((ROOT/"depth1-off.invocation.json").read_text())
    require(report["prompt_token_ids"] == list(map(int,invocation["argv"][6].split(','))),"frozen prompt")
    require(report["prompt_tokens"] == 106 and report["depth"] == 1 and report["kv_dtype"] == "bf16" and report["stream_forward"]["split_attention"]["capacity"] == 108,"geometry")
    require(all(report["stream_forward"][key]["mode"] == "off" for key in ["decode_graph","verify_graph"]),"graphs off/off")
    require(suffix["G_tokens"] == [report["pending_token"],report["reference_greedy"][0]] == [760,9662],"actual G inputs")
    require(suffix["W_verify_input_depth1_accepted0"] == report["cases"][0]["verify_input"] == [760,9663],"actual W case input")
    require(len(recurrence["endpoints"]) == 4 and all(endpoint["equal"] and all(endpoint[name]["equal_bits"] and endpoint[name]["left"] == endpoint[name]["right"] for name in ["hidden","history","recurrent"]) and endpoint["cursor"]["equal"] and endpoint["poison"]["equal"] for endpoint in recurrence["endpoints"]),"four G endpoint guards")
    require(suffix["W_endpoint_guards"] == [True,True],"W guards")
    endpoints = [suffix[name] for name in ["W_unrecorded_endpoint","W_recorded_endpoint","W_paused_endpoint"]]
    require(endpoints[0] == endpoints[1] == endpoints[2],"W full hidden/history/recurrent/cursor/poison endpoints")
    require(endpoints[0]["cursor_past"] == data["base"]["cursor_past"] and endpoints[0]["cursor_poisoned"] == data["base"]["cursor_poisoned"] == False,"W cursor/poison initial equality")
    given = recurrence["same_operand_control"]
    fixtures = [fixture(given["fixture"],"G"),fixture(suffix["W_fixture"],"W")]
    outputs = [results(given["raw_results"],"G"),results(suffix["W_raw_results"],"W")]
    require(digest(fixtures[0]["S0_fp32"]) == digest(fixtures[1]["S0_fp32"]) == data["base"]["recurrent"],"S0 initial/snapshot binding")
    initial_history = struct.pack('<'+'H'*len(data["base"]["history_bf16_bits"]),*data["base"]["history_bf16_bits"])
    require(fixtures[0]["H0_bf16"] == fixtures[1]["H0_bf16"] == initial_history,"H0 initial/snapshot binding")
    require(digest(outputs[1]["M2"]["state_fp32"]) == endpoints[0]["recurrent"],"W scratch to live endpoint")
    classifications = [closure(f,r,a) for f,r,a in zip(fixtures,outputs,[given,suffix["W_same_operand_control"]])]
    left,right = fixtures
    prepared = []
    for label,key,start,size,width in [("S0","S0_fp32",0,3145728,4),("H0","H0_bf16",0,61440,2),("projected_p0","B_postprep_history_bf16",20480,20480,2),("Q","Q_fp32",0,8192,4),("K","K_fp32",0,8192,4),("conv_QKV","conv_QKV_bf16_stride10240",0,20480,2),("beta","beta_bf16",0,96,2),("decay","decay_fp32",0,192,4)]:
        if not comparison(label,(left[key][start:start+size],right[key][start:start+size]),width):
            prepared.append(label)
    left,right = outputs
    checks = []
    checks.append(("recorded_prestate",all(comparison(side+".prestate",(r["recorded_prestate_fp32"],f["S0_fp32"]),4) for side,r,f in zip(["G","W"],outputs,fixtures))))
    checks.append(("recorded_delta_row0",comparison("delta.row0",(left["recorded_delta_fp32"][:24576],right["recorded_delta_fp32"][:24576]),4)))
    checks.append(("O1_state",comparison("O1.state",(left["O1"]["state_fp32"],right["O1"]["state_fp32"]),4)))
    for name,section,key,size,width in [("ordinary_bf16_row0","M2","output_bf16",12288,2),("ordinary_fp32_row0","M2","output_fp32",24576,4),("recorded_bf16_row0","recorded_M2","output_bf16",12288,2),("recorded_fp32_row0","recorded_M2","output_fp32",24576,4)]:
        checks.append((name,comparison(name,(left[section][key][:size],right[section][key][:size]),width)))
    readouts = []
    for key,size,width in [("output_bf16",12288,2),("output_fp32",24576,4)]:
        readouts.append(comparison("O1.cross."+key,(left["O1"][key],right["O1"][key]),width))
        for side,result in zip(["G","W"],outputs):
            for section in ["M2","recorded_M2"]:
                readouts.append(comparison(side+".O1."+section+"."+key,(result["O1"][key],result[section][key][:size]),width))
    checks.append(("O1_readouts",all(readouts)))
    states = [comparison("prefix1.state.cross",(left["fold_prefixes"][0]["state_fp32"],right["fold_prefixes"][0]["state_fp32"]),4)]
    histories = [comparison("prefix1.history.cross",(left["fold_prefixes"][0]["history_bf16"],right["fold_prefixes"][0]["history_bf16"]),2)]
    for side,result,fixture_data in zip(["G","W"],outputs,fixtures):
        states.append(comparison(side+".prefix1.O1",(result["fold_prefixes"][0]["state_fp32"],result["O1"]["state_fp32"]),4))
        histories.append(comparison(side+".prefix1.H0last2+p0",(result["fold_prefixes"][0]["history_bf16"],fixture_data["H0_bf16"][20480:]+fixture_data["B_postprep_history_bf16"][20480:40960]),2))
    checks.extend([("prefix1_state",all(states)),("prefix1_history",all(histories))])
    downstream = [name for name,valid in checks if not valid]
    expected_stage = "prepared-prefix" if prepared else "downstream-prefix" if downstream else "fixed-fixture-prefix-invariance"
    prefix_status = "FAIL" if prepared or downstream else "PASS"
    require(suffix["stage"] == expected_stage and suffix["status"] == prefix_status and suffix["prepared_prefix_failures"] == prepared and suffix["downstream_prefix_failures"] == downstream,"actual suffix stage/failure classification")
    status = "INVALID" if ERRORS else "FAIL" if prefix_status == "FAIL" or any(c["status"] == "FAIL" for c in classifications) else "PASS"
    summary = {"status":status,"errors":ERRORS,"prefix_status":prefix_status,"stage":expected_stage,"prepared_failures":prepared,"downstream_failures":downstream,"G_closure":classifications[0],"W_closure":classifications[1],"full_prior_report_preserved":preserved,"raw_arrays":ARRAYS,"comparisons":COMPARISONS,"native_mtp_admitted":False,"timing_claim":False,"performance_claim":False,"quality_claim":False,"sanitizer_claim":False,"earliest_arithmetic_cause_claim":False}
    (ROOT/"independent-observation.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps({key:value for key,value in summary.items() if key not in ["raw_arrays","comparisons"]},indent=2))
    return 2 if ERRORS else 1 if status == "FAIL" else 0

if __name__ == "__main__":
    sys.exit(main())
