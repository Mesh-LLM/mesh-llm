#!/usr/bin/env bash
# Deterministic fixtures for the qualification script's embedded safety parser.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONDONTWRITEBYTECODE=1
python3 - "$SCRIPT_DIR/attention-sliced-qualify.sh" <<'PY'
import json
import pathlib
import subprocess
import sys
import tempfile

source = pathlib.Path(sys.argv[1]).read_text()
marker = '                    python3 - "$OUT" "$fused" "$rows" "$check" "$KERNEL" <<\'PY\'\n'
if source.count(marker) != 1:
    raise SystemExit("expected exactly one embedded safety parser")
body = source.split(marker, 1)[1]
parser, terminator, _ = body.partition("\nPY\n")
if not terminator:
    raise SystemExit("missing safety parser heredoc terminator")
compile(parser, str(sys.argv[1]) + ":safety-parser", "exec")

kernel = "fp8_a16_sliced_t16_w4s1"
passed = 0


def launch_log(count, tool):
    lines = []
    for index in range(count):
        lines.extend([
            f"========= Launch #{index}",
            f"=========   Kernel: {kernel}",
        ])
    # Neither a filtered target nor an unrelated launch counts as coverage.
    lines.extend([
        f"========= Launch #{count} (filtered)",
        f"=========   Kernel: {kernel}",
        f"========= Launch #{count + 1}",
        "=========   Kernel: unrelated_kernel",
    ])
    summary = (
        "========= RACECHECK SUMMARY: 0 hazards"
        if tool == "racecheck" else "========= ERROR SUMMARY: 0 errors"
    )
    return "\n".join(lines + [summary]) + "\n"


with tempfile.TemporaryDirectory(prefix="attention-safety-contract-") as temporary:
    root = pathlib.Path(temporary)

    def case(name, fused, rows, off, on, expected_error=None,
             tool="memcheck", bad_rc=None, log_override=None):
        global passed
        out = root / name
        out.mkdir()
        for arm, count in (("off", off), ("on", on)):
            label = f"fused-{fused}-r{rows}-{tool}-{arm}"
            rc = 3 if arm == bad_rc else 0
            (out / f"{label}.exit-code").write_text(f"{rc}\n")
            text = launch_log(count, tool)
            if log_override is not None and arm == log_override[0]:
                text = log_override[1]
            (out / f"{label}.sanitizer.log").write_text(text)
        result = subprocess.run(
            [sys.executable, "-c", parser, str(out), fused, str(rows), tool, kernel],
            capture_output=True, text=True, timeout=5,
        )
        if expected_error is not None:
            if result.returncode != 1 or expected_error not in result.stderr:
                raise AssertionError(
                    f"{name}: expected rejection containing {expected_error!r}; "
                    f"rc={result.returncode}, stdout={result.stdout!r}, "
                    f"stderr={result.stderr!r}"
                )
        else:
            if result.returncode != 0:
                raise AssertionError(
                    f"{name}: expected acceptance; rc={result.returncode}, "
                    f"stdout={result.stdout!r}, stderr={result.stderr!r}"
                )
            report = json.loads(
                (out / f"fused-{fused}-r{rows}-{tool}-routes.json").read_text()
            )
            assert report["rows"] == rows, name
            assert report["fused_quant"] == fused, name
            assert report["tool"] == tool, name
            assert report["instrumented_target_launches"] == {
                "off": off, "on": on,
            }, name
            assert report["total_launches"] == {
                "off": off + 2, "on": on + 2,
            }, name
        passed += 1
        print(f"PASS {name}", flush=True)

    # Exercise all three tools and the complete target row window.
    for tool in ("memcheck", "synccheck", "racecheck"):
        for rows in (9, 10, 11):
            case(f"{tool}-fused-off-r{rows}-equal",
                 "off", rows, 2, 2, tool=tool)
            case(f"{tool}-fused-on-r{rows}-increased",
                 "on", rows, 1, 2, tool=tool)
        case(f"{tool}-fused-on-r11-off-zero",
             "on", 11, 0, 1, tool=tool)
        case(f"{tool}-fused-on-equal-rejected", "on", 9, 2, 2,
             "no additional instrumented sliced launches", tool=tool)
        case(f"{tool}-fused-on-decreased-rejected", "on", 9, 2, 1,
             "no additional instrumented sliced launches", tool=tool)
        case(f"{tool}-fused-off-difference-rejected", "off", 9, 1, 2,
             "fused-off target route counts differ", tool=tool)
        for fused in ("off", "on"):
            case(f"{tool}-{fused}-missing-on-coverage", fused, 11, 0, 0,
                 "no instrumented target launches", tool=tool)

        for arm in ("off", "on"):
            case(f"{tool}-{arm}-nonzero-exit", "on", 9, 1, 2,
                 "nonzero tool exit", tool=tool, bad_rc=arm)
            clean_summary = (
                "========= RACECHECK SUMMARY: 0 hazards\n"
                if tool == "racecheck" else "========= ERROR SUMMARY: 0 errors\n"
            )
            case(f"{tool}-{arm}-missing-launch-dump", "on", 9, 1, 2,
                 "missing launch dump", tool=tool,
                 log_override=(arm, clean_summary))
            count = 1 if arm == "off" else 2
            launch_lines = launch_log(count, tool).rsplit("\n", 2)[0] + "\n"
            wrong_summary = (
                "========= ERROR SUMMARY: 0 errors\n"
                if tool == "racecheck"
                else "========= RACECHECK SUMMARY: 0 hazards\n"
            )
            nonzero_summary = (
                "========= RACECHECK SUMMARY: 1 hazards\n"
                if tool == "racecheck" else "========= ERROR SUMMARY: 1 errors\n"
            )
            for suffix, summary in (
                ("missing", ""),
                ("mismatch", wrong_summary),
                ("nonzero", nonzero_summary),
            ):
                case(f"{tool}-{arm}-summary-{suffix}", "on", 9, 1, 2,
                     f"missing clean {tool} summary", tool=tool,
                     log_override=(arm, launch_lines + summary))

    for fused in ("off", "on"):
        for rows in (8, 12):
            for count in (0, 2):
                case(f"{fused}-boundary-r{rows}-equal-{count}",
                     fused, rows, count, count)
            for off, on in ((0, 1), (1, 0)):
                case(f"{fused}-boundary-r{rows}-different-{off}-{on}",
                     fused, rows, off, on,
                     "boundary-control target route counts differ")

print(f"ATTENTION_SAFETY_CONTRACT_TESTS_PASS cases={passed}")
PY
