# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B normalization-install.py ROOT. No workload is launched.
from __future__ import annotations

from pathlib import Path
import sys

root = Path(sys.argv[1])
prior = root.parent / "same-operand-observation-20261017.2blOQe"
source = (prior / "effective-runner.py").read_text()
source = source.replace("same-operand-repaired-20261017.fCj7Wq", "normalization-boundary-20261017.UmGwP9")
source = source.replace("1da37c323974bea9d8d52edbfe67a518285b783d37563fcb5692f76099be0d52", "fd200b8bb7b45d5f1166fabd7573fa42e99146118fd66bb8559e8d88a4af9817")
source = source.replace('CONTROLS = [', 'CONTROLS = [ROOT.parent / "same-operand-observation-20261017.2blOQe", ')
source = source.replace('manifest["./" + name]', 'manifest[name]')
source = source.replace('same-observation-check.py', 'normalization-check.py')
source = source.replace('same-operand-observation-2blOQe.service', 'normalization-observation-' + root.name.rsplit('.', 1)[1] + '.service')
source = source.replace('    initial = states()', '    initial = states()\n    assert initial[UNITS[0]]["ActiveState"] == "active" and initial[UNITS[1]]["ActiveState"] == "inactive", "unexpected initial service state"')
source = source.replace('    initial = states()', '    unit_state = json.loads((ROOT / "unit-running.json").read_text())\n    assert "MemoryMax=51539607552" in unit_state["show"] and "KillMode=control-group" in unit_state["show"], "unit resource/cleanup binding"\n    initial = states()')
source = source.replace('    assert observed.returncode in [0, 1, 2], "checker process failure"', '    assert observed.returncode == 0, "normalization INVALID/FAIL, no retry"')
source = source.replace('    sources = [BUILD / "src" / name for name in json.loads((ROOT / "local-diagnostic-sources.json").read_text())]', '    sources = [BUILD / "src" / line.split("  ", 1)[1] for line in (BUILD / "source-before.sha256").read_text().splitlines()]')
source = source.replace('    bound = [path for path in bound if path.is_file()]', '    bound = [path for path in bound if path.is_file()]\n    bound.append(Path("/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer"))')
source = source.replace('    save("preservation-before.json", before_hashes)', '    save("preservation-before.json", before_hashes)\n    expected_source = dict(line.split("  ", 1)[::-1] for line in (BUILD / "source-before.sha256").read_text().splitlines())\n    assert all(before_hashes[str(BUILD / "src" / name)] == value for name, value in expected_source.items()), "full source build manifest changed"\n    assert json.loads((ROOT / "local-full-before.json").read_text()) == expected_source, "full local/build source mismatch"')
(root / "runner.py").write_text(source)
compile(source, str(root / "runner.py"), "exec")
