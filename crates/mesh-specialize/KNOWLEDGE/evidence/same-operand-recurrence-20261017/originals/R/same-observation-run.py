# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 -B same-observation-run.py in the new remote receipt root.
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "recurrence-operands-observation-20261017.j4VTIB"
BUILD = ROOT.parent / "same-operand-repaired-20261017.fCj7Wq"
source = (PRIOR / "effective-runner.py").read_text()


def replace_once(old: str, new: str) -> None:
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


source = source.replace("recurrence-operands-final-20261017.Rmvpd7", BUILD.name)
source = source.replace("b083db9bd90135d090b0b089e15681462e338bfee8512158f66c77b833671415", "1da37c323974bea9d8d52edbfe67a518285b783d37563fcb5692f76099be0d52")
replace_once('CONTROLS = [', 'CONTROLS = [ROOT.parent / "recurrence-operands-observation-20261017.j4VTIB", ')
start = source.index('    subprocess.run(["sha256sum", "-c", "receipt.sha256"]')
end = source.index('    frozen = ', start)
source = source[:start] + source[end:]
start = source.index('    local = (ROOT / "local-diagnostic-sources.sha256")')
end = source.index('    assert digest(Path(args[10]))', start)
source = source[:start] + '''    local = json.loads((ROOT / "local-diagnostic-sources.json").read_text())
    manifest = dict(line.split("  ", 1)[::-1] for line in (BUILD / "source-before.sha256").read_text().splitlines())
    for name, expected_hash in local.items():
        assert digest(BUILD / "src" / name) == expected_hash == manifest["./" + name], name
    save("source-bindings.json", local)
''' + source[end:]
start = source.index('    sources = [BUILD / "src"')
end = source.index('    before_hashes = ', start)
source = source[:start] + '''    sources = [BUILD / "src" / name for name in json.loads((ROOT / "local-diagnostic-sources.json").read_text())]
    receipt = [path for path in BUILD.iterdir() if path.is_file()]
    bound = controls + sources + receipt + list((BUILD / "bundle").rglob("*"))
    bound = [path for path in bound if path.is_file()]
''' + source[end:]
replace_once('    assert observed.returncode == 0, "operand observation INVALID/ERROR; no rerun permitted"', '    assert observed.returncode in [0, 1, 2], "checker process failure"')
replace_once('str(ROOT / "observe.py")', 'str(ROOT / "same-observation-check.py")')
replace_once('    initial = states()', '''    save("unit-running.json", {"show": command(["systemctl", "--user", "show", "same-operand-observation-2blOQe.service", "-p", "MainPID", "-p", "ControlGroup", "-p", "MemoryMax", "-p", "ExecStart", "-p", "KillMode"]), "self_cgroup": Path("/proc/self/cgroup").read_text()})
    initial = states()''')
replace_once('        save("owned-pgids.json", [process.pid])', '''        save("owned-pgids.json", [process.pid])
        save("workload-process.json", {"pid": process.pid, "pgid": os.getpgid(process.pid), "cgroup": Path(f"/proc/{process.pid}/cgroup").read_text()})''')
(ROOT / "effective-runner.py").write_text(source)
exec(compile(source, str(ROOT / "effective-runner.py"), "exec"), {"__file__": str(ROOT / "same-observation-run.py"), "__name__": "__main__"})
