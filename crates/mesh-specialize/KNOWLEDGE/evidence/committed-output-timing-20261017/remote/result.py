# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# Run: python3 result.py FRESH_ROOT
import hashlib
import json
import pathlib
import re
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
names = ("host-build", "ptx-build", "timing-tests", "accounting-tests", "report-tests",
         "check", "clippy", "xtask-tests", "baseline-clippy", "baseline-accounting-tests")
receipts = {name: int((root / (name + ".exit")).read_text()) for name in names}
tests = {}
for name, expected in (("timing-tests", 7), ("accounting-tests", 10), ("report-tests", 1),
                       ("xtask-tests", 5), ("baseline-accounting-tests", 7)):
    log = (root / (name + ".log")).read_text()
    summary = re.search(r"test result: ok\. (\d+) passed; (\d+) failed", log)
    assert summary and int(summary[1]) == expected and int(summary[2]) == 0
    tests[name] = {"passed": int(summary[1]), "failed": int(summary[2])}
diagnostics = {}
for name in ("clippy", "baseline-clippy"):
    log = (root / (name + ".log")).read_text()
    diagnostics[name] = re.findall(r"^error: (.+)$", log, re.MULTILINE)
same_diagnostics = diagnostics["clippy"] == diagnostics["baseline-clippy"]
assert same_diagnostics
hashes = {}
for name in ("bundle/xtask", "bundle/probes.ptx", "source.tar", "worktree.diff", "build.sh",
             "provenance.py", "gpu-followup.sh", "tooling/rustup"):
    with (root / name).open("rb") as stream:
        hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
assert hashes["bundle/probes.ptx"] == manifest["control_hashes_verified"]["bundle/probes.ptx"]
health = subprocess.run(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}",
                         "http://127.0.0.1:1235/health"], capture_output=True, text=True, check=True).stdout
services = {name: subprocess.run(["systemctl", "--user", "is-active", name],
                                 capture_output=True, text=True, check=False).stdout.strip()
            for name in ("ninfer-qwen38", "battlecity-comfy")}
assert health == "200" and services == {"ninfer-qwen38": "active", "battlecity-comfy": "inactive"}
result = {
    "verdict": "FAIL" if any(receipts[name] != 0 for name in names) else "PASS",
    "build_and_deterministic_tests": "PASS", "provenance": "PASS", "ptx_identity": "PASS",
    "warning_denied_clippy": "FAIL", "clippy_matches_untouched_baseline": same_diagnostics,
    "clippy_diagnostics": diagnostics, "exit_codes": receipts, "tests": tests,
    "hashes": hashes, "head": manifest["head"], "root": str(root),
    "health_http_status": health, "services": services,
    "other_active_cargo_jobs_after_our_completion": subprocess.run(
        ["ps", "-C", "cargo,rustc", "-o", "pid,ppid,comm,args"],
        capture_output=True, text=True, check=False).stdout,
    "gpu_lock": "/tmp/mesh-specialize-gpu0.lock", "gpu_workloads_run": False,
    "gpu_lock_held": False, "gpu_qa_status": "NOT RUN; parent assignment required",
    "followup": "GPU_QA_APPROVED=yes bash " + str(root / "gpu-followup.sh"),
    "followup_scope": "control/instrumented; story-128 and automatic-chunked pg19-8k; plain/mtp1/mtp4; explicit graph on/eager off; tails 2..6 and 256; both EOS fixtures",
    "limits": ["Overall FAIL is pre-existing baseline Clippy debt; no source fixes attempted.",
               "Host deterministic tests cannot prove GPU output identity or instrumentation overhead.",
               "Plain benchmark does not honor speculative EOS stop; compare per-build/mode semantics, not plain-vs-MTP output lengths.",
               "Service capacity approval required before GPU QA; this task left inference untouched.",
               "Combined Clippy fails in mesh-specialize before checking xtask; xtask check/build and five model-bench tests pass.",
               "LSP bash/basedpyright unavailable; shell syntax and executable Python provenance validation used.",
               "Source snapshot tar carries macOS provenance xattr PAX metadata ignored by GNU tar; only git-listed file bodies and the named untracked helper are archived."],
}
(root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
