#!/usr/bin/env bash
# Host-only fixtures execute the timing parser extracted from the qualification script.
set -euo pipefail
[[ $# -le 1 ]] || {
    printf 'usage: bash %s [attention-sliced-qualify.sh]\n' "$0" >&2
    exit 2
}
QUALIFY=${1:-"$(dirname "$0")/attention-sliced-qualify.sh"}
python3 - "$QUALIFY" <<'PY'
import copy
import json
import pathlib
import subprocess
import sys
import tempfile

source = pathlib.Path(sys.argv[1]).read_text()
marker = """python3 - "$OUT" "$kv" "$rows" "$pair" <<'PY'\n"""
if source.count(marker) != 1:
    raise SystemExit("expected exactly one embedded timing parser")
tail = source.split(marker, 1)[1]
if "\nPY\n" not in tail:
    raise SystemExit("embedded timing parser terminator missing")
parser = tail.split("\nPY\n", 1)[0] + "\n"
compile(parser, "<embedded attention timing parser>", "exec")
passed = 0


def report(rows):
    prompt = list(range(100, 100 + rows))
    return {
        "completed": True,
        "prompt_tokens": rows,
        "prompt_token_ids": prompt,
        "fixed_output_tokens": 32,
        "repetition_count": 3,
        "repetitions": [
            {
                "repetition": repetition,
                "input_token_ids": prompt.copy(),
                "generated_token_ids": list(range(32)),
                "prefill_seconds": 0.1 * repetition,
                "decode_total_seconds": 0.2 * repetition,
                "native_request_wall_seconds": 0.4 * repetition,
            }
            for repetition in (1, 2, 3)
        ],
    }


def run_case(base, name, rows=9, mutate=None, error=None, different=False):
    global passed
    out = base / name
    out.mkdir()
    prompt = list(range(100, 100 + rows))
    (out / f"p{rows}.txt").write_text(",".join(map(str, prompt)) + "\n")
    reports = {"off": report(rows), "on": report(rows)}
    if different:
        for rep in reports["on"]["repetitions"]:
            rep["generated_token_ids"][0] = 999
    if mutate:
        mutate(reports)
    paths = {}
    for arm, value in reports.items():
        paths[arm] = out / f"fp8-r{rows}-p0-{arm}.json"
        # Python's JSON decoder accepts NaN/Infinity; the parser must reject them.
        paths[arm].write_text(json.dumps(value, allow_nan=True) + "\n")
    result = subprocess.run(
        [sys.executable, "-", str(out), "fp8", str(rows), "0"],
        input=parser, text=True, capture_output=True, timeout=10,
    )
    receipt = out / f"fp8-r{rows}-p0-comparison.json"
    if error is not None:
        expected = error.format(path=paths["off"]) + "\n"
        if result.returncode != 1 or result.stderr != expected or receipt.exists():
            raise AssertionError(
                f"{name}: expected rc=1, stderr={expected!r}, no receipt; "
                f"got rc={result.returncode}, stderr={result.stderr!r}, "
                f"receipt={receipt.exists()}"
            )
    else:
        if result.returncode != 0 or result.stderr:
            raise AssertionError(
                f"{name}: rc={result.returncode}, stderr={result.stderr!r}"
            )
        value = json.loads(receipt.read_text())
        if [r["repetition"] for r in value["repetitions"]] != [1, 2, 3]:
            raise AssertionError(f"{name}: receipt repetition numbering differs")
        if value["identity_gated"] != (rows in (8, 12)):
            raise AssertionError(f"{name}: incorrect identity gate")
        if [r["token_ids_identical"] for r in value["repetitions"]] != [not different] * 3:
            raise AssertionError(f"{name}: incorrect identity observations")
    passed += 1
    print(f"PASS {name}")


with tempfile.TemporaryDirectory(prefix="attention-timing-contract-") as directory:
    base = pathlib.Path(directory)
    for rows in (8, 9, 10, 11, 12):
        run_case(base, f"valid-identical-r{rows}", rows=rows)
    for rows in (9, 10, 11):
        run_case(base, f"valid-changed-ids-r{rows}", rows=rows, different=True)
    for rows in (8, 12):
        run_case(
            base, f"reject-control-ids-r{rows}", rows=rows, different=True,
            error="unchanged-control generated IDs differ: repetition 1",
        )

    run_case(
        base, "missing-repetitions",
        mutate=lambda r: r["off"].pop("repetitions"),
        error="expected three repetitions: {path}",
    )
    run_case(
        base, "short-repetitions",
        mutate=lambda r: r["off"]["repetitions"].pop(),
        error="expected three repetitions: {path}",
    )
    for index in range(3):
        run_case(
            base, f"wrong-numbering-rep{index + 1}",
            mutate=lambda r, i=index: r["off"]["repetitions"][i].update(repetition=i),
            error=f"repetition/prompt mismatch: {{path}} repetition {index + 1}",
        )
    for field in ("prefill_seconds", "decode_total_seconds",
                  "native_request_wall_seconds"):
        for label, value in (
            ("zero", 0.0), ("nan", float("nan")),
            ("positive-infinity", float("inf")),
            ("negative-infinity", float("-inf")),
        ):
            for index in range(3):
                run_case(
                    base, f"{field}-{label}-rep{index + 1}",
                    mutate=lambda r, f=field, v=value, i=index:
                        r["off"]["repetitions"][i].update({f: v}),
                    error=f"invalid {field}: {{path}} repetition {index + 1}",
                )
    run_case(
        base, "report-prompt-ids-mismatch",
        mutate=lambda r: r["off"].update(prompt_token_ids=[1] * 9),
        error="benchmark protocol mismatch: {path}",
    )
    run_case(
        base, "report-prompt-count-mismatch",
        mutate=lambda r: r["off"].update(prompt_tokens=8),
        error="benchmark protocol mismatch: {path}",
    )
    for index in range(3):
        run_case(
            base, f"repetition-prompt-mismatch-rep{index + 1}",
            mutate=lambda r, i=index:
                r["off"]["repetitions"][i].update(input_token_ids=[1] * 9),
            error=f"repetition/prompt mismatch: {{path}} repetition {index + 1}",
        )
    for label, ids in (
        ("short", list(range(31))),
        ("noninteger", [1.5] + list(range(31))),
        ("boolean", [True] + list(range(31))),
    ):
        run_case(
            base, f"generated-ids-{label}",
            mutate=lambda r, ids=copy.deepcopy(ids):
                r["off"]["repetitions"][0].update(generated_token_ids=ids),
            error="invalid generated IDs: {path} repetition 1",
        )
print(f"ATTENTION_TIMING_CONTRACT_TESTS_PASS cases={passed}")
PY
