# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B run.py, once, in the fresh observation directory.
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "layer00-gdn-observation-20261017.CHtelv"
BUILD = ROOT.parent / "recurrence-operands-final-20261017.Rmvpd7"
source = (OLD / "run.py").read_text()


def replace_once(old: str, new: str) -> None:
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace_once('"layer00-gdn-20261017.Op6pl1"', '"recurrence-operands-final-20261017.Rmvpd7"')
replace_once('"5ce24dfdf191aef1ebb31913ee80e7e8d93b425a7fc7dcd9a700b9e2ac259b6d"', '"b083db9bd90135d090b0b089e15681462e338bfee8512158f66c77b833671415"')
replace_once('CONTROLS = [EAGER,', 'CONTROLS = [ROOT.parent / "layer00-gdn-observation-20261017.CHtelv", EAGER,')
replace_once('    assert actual == expected', '''    assert actual == expected
    assert frozen == json.loads((ROOT.parent / "layer00-gdn-observation-20261017.CHtelv/frozen-invocation.json").read_text())
    local = (ROOT / "local-diagnostic-sources.sha256").read_bytes()
    assert local == (BUILD / "diagnostic-sources.sha256").read_bytes()
    save("source-bindings.json", {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in local.decode().splitlines()})
    subprocess.run(["sha256sum", "--quiet", "-c", str(BUILD / "diagnostic-sources.sha256")], cwd=BUILD / "src", check=True, timeout=30)
    assert digest(Path(args[10])) == digest(ROOT.parent / "layer00-gdn-20261017.Op6pl1/bundle/probes.ptx")''')
replace_once('    bound = controls + sources + [path for path in BUILD.rglob("*") if path.is_file() and "src" not in path.relative_to(BUILD).parts and "baseline" not in path.relative_to(BUILD).parts]', '''    receipt = [BUILD / line.split("  ", 1)[1] for line in (BUILD / "receipt.sha256").read_text().splitlines()]
    bound = controls + sources + receipt + [BUILD / "receipt.sha256", BUILD / "diagnostic-sources.sha256"]''')
replace_once('    save("workload-verdict.json",', '''    assert rc == 1 and not timed_out, "expected unchanged workload failure"
    assert checked.returncode == 1, "expected unchanged strict checker failure"
    assert observed.returncode == 0, "operand observation INVALID/ERROR; no rerun permitted"
    save("workload-verdict.json",''')
(ROOT / "effective-runner.py").write_text(source)
exec(compile(source, str(ROOT / "effective-runner.py"), "exec"), {"__file__": str(ROOT / "run.py"), "__name__": "__main__"})
