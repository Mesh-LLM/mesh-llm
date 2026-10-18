# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B n5-prepare.py. Creates runner only in this temporary directory.
from __future__ import annotations

from pathlib import Path

TEMP = Path(__file__).resolve().parent
REPO = Path("/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime")
source = (REPO / "crates/mesh-specialize/KNOWLEDGE/evidence/same-verify-recovery-20261018/run/runner.py").read_text()
source = source.replace('BUILD = ROOT.parent / "same-verify-recovery-20261018.qRl47J"', 'BUILD = ROOT.parent / "n5-verify-recovery-20261018.1OOgEk"')
source = source.replace('UNITS = [', 'CONTROLS += [ROOT.parent / "same-verify-observation-20261018.PJdhdM"]\nUNITS = [', 1)
source = source.replace('frozen = json.loads((CONTROLS[0] / "depth1-off.invocation.json").read_text())', 'frozen = json.loads((ROOT.parent / "same-verify-observation-20261018.PJdhdM/depth1-off.invocation.json").read_text())')
source = source.replace('frozen["env"]["PATH"] = "/opt/cuda/bin:" + frozen["env"]["PATH"]', 'assert {key for key in frozen["env"] if key.startswith("MESH_SPECIALIZE_")} == {"MESH_SPECIALIZE_KV_DTYPE", "MESH_SPECIALIZE_DECODE_GRAPH", "MESH_SPECIALIZE_VERIFY_GRAPH"}')
source = source.replace('args = list(frozen["argv"])', 'args = list(frozen["argv"])\n    args[8] = "4"\n    frozen["derived_capacity"] = 111')
source = source.replace('assert args[8] == "1"', 'assert args[8] == "4"')
source = source.replace('frozen["derived_capacity"] == 108', 'frozen["derived_capacity"] == 111')
source = source.replace('depth1-off.json', 'depth4-off.json').replace('save("depth1-off.invocation.json", invocation)', 'save("depth4-off.invocation.json", invocation)')
source = source.replace('depth1-off.stdout', 'depth4-off.stdout').replace('depth1-off.stderr', 'depth4-off.stderr')
source = source.replace('same-verify-observation-20261018.PJdhdM/depth1-off.invocation.json', 'same-verify-observation-20261018.PJdhdM/depth1-off.invocation.json')
source = source.replace('cf4a51267b3bf4cef91c45f4f9c6de804feef0d7c488d5a16d41b4f55ba0866e', '7ca3910c4c8c728d8231043d2ff57dcd200143a5cd227f153e4d796f3a581191')
source = source.replace('BUILD / "owned-before.sha256"', 'BUILD / "owned-final.sha256"')
source = source.replace('same-verify-observation-" + ROOT.name', 'n5-verify-observation-" + ROOT.name')
source = source.replace('str(ROOT / "depth4-off.json"), "1",', 'str(ROOT / "depth4-off.json"), "4",')
source = source.replace('str(EAGER / "check.py")', 'str(ROOT / "legacy-check.py")')
source = source.replace('str(ROOT / "recovery-check.py")', 'str(ROOT / "n5-observation-check.py")')
source = source.replace('    with (ROOT / "strict-check.json").open', '    report = json.loads((ROOT / "depth4-off.json").read_bytes())\n    save("legacy-snapshot.json", {key: report[key] for key in ["all_passed", "cases", "native_mtp_admitted"]})\n    with (ROOT / "strict-check.json").open')
source = source.replace('assert observed.returncode in [0, 1, 2]', 'assert observed.returncode in [0, 1, 2, 3]')
source = source.replace('4d85d3c2f94c0534d0294bb740ba4aadb3e51d71', 'b8a58f629ed6a321edcbe53f572927c8747ba3ce')
source = source.replace('    assert digest(BUILD / "source-before.sha256") == "f695e28c34bc06e9102a09a555038557bcaed65fdb7f85399aba039d2c95cd02"\n', '')
source = source.replace('ce845fd882a4aad8523faf1fe997c4e0d41331fdc76d3637fb4eb3dab52e1356', 'df03130d1b9149c55bef49c79152cd8e1ff6e6e467391cadf06994630fff9933')
source = source.replace('"required": 192, "attempted": 0, "NOTRUN": 192', '"required": 480, "attempted": 0, "NOTRUN": 480')
source = source.replace('        if present:\n            os.killpg(process.pid, signal.SIGKILL)', '        if present:\n            os.killpg(process.pid, signal.SIGTERM)\n            try:\n                process.wait(timeout=10)\n            except subprocess.TimeoutExpired:\n                pass\n            if members(process.pid):\n                os.killpg(process.pid, signal.SIGKILL)')
source = source.replace('            os.killpg(process.pid, signal.SIGKILL)\n            rc = process.wait(timeout=30)', '            os.killpg(process.pid, signal.SIGTERM)\n            try:\n                rc = process.wait(timeout=10)\n            except subprocess.TimeoutExpired:\n                os.killpg(process.pid, signal.SIGKILL)\n                rc = process.wait(timeout=30)')
source = source.replace('    save("source-bindings.json", owned_manifest)', '    save("source-bindings.json", owned_manifest)\n    assert owned_manifest == json.loads((ROOT / "local-source-bindings.json").read_text()), "local source mismatch"')
(TEMP / "n5-runner.py").write_text(source)
