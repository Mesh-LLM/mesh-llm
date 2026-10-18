# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 run.py, once, in its installed observation directory.
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
BUILD = ROOT.parent / "same-verify-recovery-20261018.qRl47J"
EAGER = ROOT.parent / "target-recovery-eager-20261017.5WSFKJ"
CONTROLS = [ROOT.parent / "suffix-causality-observation-20261017.MwlMc8", ROOT.parent / "normalization-observation-20261017.5rdDoQ", ROOT.parent / "same-operand-observation-20261017.2blOQe", ROOT.parent / "recurrence-operands-observation-20261017.j4VTIB", ROOT.parent / "layer00-gdn-observation-20261017.CHtelv", EAGER, ROOT.parent / "target-recovery-20261017.r2ZjmM", ROOT.parent / "target-recovery-fused-20261017.1w1kbP"]
UNITS = ["ninfer-qwen38.service", "battlecity-comfy.service"]
owned: list[subprocess.Popen] = []
paused: list[str] = []


def save(name: str, value) -> None:
    (ROOT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def command(args: list[str]) -> str:
    return subprocess.run(args, capture_output=True, text=True, check=True, timeout=120).stdout


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def states():
    return {unit: dict(line.split("=", 1) for line in command(["systemctl", "--user", "show", unit, "-p", "Id", "-p", "LoadState", "-p", "ActiveState", "-p", "SubState", "-p", "MainPID", "-p", "ControlGroup"]).splitlines()) for unit in UNITS}


def gpu() -> list[int]:
    return [int(line) for line in command(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]).splitlines() if line.strip()]


def health(name: str) -> bool:
    result = subprocess.run(["curl", "-sS", "--max-time", "5", "-o", str(ROOT / (name + ".body")), "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True, timeout=10)
    save(name + ".json", {"rc": result.returncode, "http_status": result.stdout, "stderr": result.stderr})
    return result.returncode == 0 and result.stdout == "200"


def members(pgid: int) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                if os.getpgid(int(entry.name)) == pgid:
                    found.append(int(entry.name))
            except ProcessLookupError:
                continue
    return found


def reap() -> None:
    for process in owned:
        present = members(process.pid)
        if present:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=30)
        deadline = time.monotonic() + 30
        while members(process.pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        remaining = members(process.pid)
        save(f"cleanup-pgid-{process.pid}.json", {"pgid": process.pid, "before_kill": present, "remaining": remaining})
        assert not remaining, "owned process group remains; services not restored"


def interrupted(signum: int, frame) -> None:
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)


def run() -> None:
    frozen = json.loads((CONTROLS[0] / "depth1-off.invocation.json").read_text())
    save("frozen-invocation.json", frozen)
    inherited = {key: value for key, value in os.environ.items() if key.startswith("MESH_SPECIALIZE_")}
    save("cleared-inherited-selectors.json", inherited)
    for key in inherited:
        del os.environ[key]
    frozen["env"]["PATH"] = "/opt/cuda/bin:" + frozen["env"]["PATH"]
    args = list(frozen["argv"])
    args[0] = str(BUILD / "bundle/xtask")
    args[args.index("--ptx") + 1] = str(BUILD / "bundle/probes.ptx")
    args[args.index("--output") + 1] = str(ROOT / "depth1-off.json")
    assert args[1:3] == ["specialize", "qwen-stream-verify-check"]
    assert args[3::2] == ["--artifact", "--tokens", "--depth", "--ptx", "--device", "--output"]
    assert args[8] == "1" and args[12] == "0"
    tokens = [int(value) for value in args[6].split(",")]
    assert len(tokens) == 106 and frozen["derived_capacity"] == 108
    assert frozen["env"]["MESH_SPECIALIZE_DECODE_GRAPH"] == frozen["env"]["MESH_SPECIALIZE_VERIFY_GRAPH"] == "off"
    assert frozen["env"]["CUDA_VISIBLE_DEVICES"] == "0" and frozen["env"]["MESH_SPECIALIZE_KV_DTYPE"] == "bf16"
    assert "MESH_SPECIALIZE_VERIFY_FUSED_GDN" not in frozen["env"]
    save("prompt.json", tokens)
    invocation = {**frozen, "argv": args}
    save("depth1-off.invocation.json", invocation)
    expected = {args[0]: "cf4a51267b3bf4cef91c45f4f9c6de804feef0d7c488d5a16d41b4f55ba0866e", args[10]: "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e", args[4]: "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"}
    actual = {path: digest(Path(path)) for path in expected}
    save("artifact-bindings.json", actual)
    assert actual == expected
    manifest = dict(line.split("  ", 1)[::-1] for line in (BUILD / "source-before.sha256").read_text().splitlines())
    owned_manifest = dict(line.split("  ", 1)[::-1] for line in (BUILD / "owned-before.sha256").read_text().splitlines())
    assert len(owned_manifest) == 28
    for name, expected_hash in owned_manifest.items():
        assert digest(BUILD / "src" / name) == expected_hash == manifest[name], name
    save("source-bindings.json", owned_manifest)
    assert digest(Path(args[10])) == digest(ROOT.parent / "layer00-gdn-20261017.Op6pl1/bundle/probes.ptx")
    assert health("health-before")
    save("unit-running.json", {"show": command(["systemctl", "--user", "show", "same-verify-observation-" + ROOT.name.rsplit('.', 1)[1] + ".service", "-p", "MainPID", "-p", "ControlGroup", "-p", "MemoryMax", "-p", "ExecStart", "-p", "KillMode"]), "self_cgroup": Path("/proc/self/cgroup").read_text()})
    unit_state = json.loads((ROOT / "unit-running.json").read_text())
    assert "MemoryMax=51539607552" in unit_state["show"] and "KillMode=control-group" in unit_state["show"], "unit resource/cleanup binding"
    initial = states()
    assert initial[UNITS[0]]["ActiveState"] == "active" and initial[UNITS[1]]["ActiveState"] == "inactive", "unexpected initial service state"
    save("services-before.json", initial)
    before = gpu()
    save("gpu-before.json", before)
    allowed = []
    for unit, state in initial.items():
        assert state["ActiveState"] in ["active", "inactive"]
        if state["ActiveState"] == "active":
            pid = int(state["MainPID"])
            assert pid > 0 and state["ControlGroup"]
            cgroup = Path(f"/proc/{pid}/cgroup").read_text()
            assert state["ControlGroup"] in cgroup
            save(unit + ".process.json", {"pid": pid, "cgroup": cgroup, "cmdline": Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")})
            allowed.append(pid)
    assert set(before) <= set(allowed), "unowned GPU0 compute process"
    for unit in UNITS:
        if initial[unit]["ActiveState"] == "active":
            paused.append(unit)
            command(["systemctl", "--user", "stop", unit])
    exclusive = gpu()
    save("gpu-exclusive.json", exclusive)
    assert not exclusive, "GPU0 not exclusive"
    (ROOT / "gpu-identity.csv").write_text(command(["nvidia-smi", "-i", "0", "--query-gpu=index,uuid,name,driver_version,memory.total,clocks.sm,clocks.mem", "--format=csv"]))
    with (ROOT / "depth1-off.stdout").open("wb") as stdout, (ROOT / "depth1-off.stderr").open("wb") as stderr:
        with (ROOT / "workload-started.json").open("x") as marker:
            json.dump({"invocations": 1, "started_unix": time.time()}, marker)
        process = subprocess.Popen(args, env=frozen["env"], cwd=frozen["cwd"], stdout=stdout, stderr=stderr, start_new_session=True)
        owned.append(process)
        save("owned-pgids.json", [process.pid])
        save("workload-process.json", {"pid": process.pid, "pgid": os.getpgid(process.pid), "cgroup": Path(f"/proc/{process.pid}/cgroup").read_text()})
        timed_out = False
        try:
            rc = process.wait(timeout=900)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            rc = process.wait(timeout=30)
        save("workload-exit.json", {"rc": rc, "timed_out": timed_out, "status": "PASS" if rc == 0 else "FAIL"})
    with (ROOT / "strict-check.json").open("wb") as stdout, (ROOT / "strict-check.stderr").open("wb") as stderr:
        checked = subprocess.run([sys.executable, "-B", str(EAGER / "check.py"), str(ROOT / "depth1-off.json"), "1", str(ROOT / "prompt.json")], stdout=stdout, stderr=stderr, timeout=30)
    save("strict-check-exit.json", {"rc": checked.returncode, "status": "PASS" if checked.returncode == 0 else "FAIL"})
    with (ROOT / "observation-check.stdout").open("wb") as stdout, (ROOT / "observation-check.stderr").open("wb") as stderr:
        observed = subprocess.run([sys.executable, "-B", str(ROOT / "recovery-check.py"), str(ROOT)], stdout=stdout, stderr=stderr, timeout=120)
    save("observation-check-exit.json", {"rc": observed.returncode, "status": "PASS" if observed.returncode == 0 else "FAIL"})
    assert rc == 1 and not timed_out, "expected unchanged workload failure"
    assert checked.returncode == 1, "expected unchanged strict checker failure"
    assert observed.returncode in [0, 1, 2], "observation checker malfunction; no retry"
    save("workload-verdict.json", {"status": "PASS" if rc == 0 and checked.returncode == 0 else "FAIL", "workload_rc": rc, "strict_checker_rc": checked.returncode, "observation_checker_rc": observed.returncode})


rc = 1
with Path("/tmp/mesh-specialize-gpu0.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        save("preflight-notrun.json", {"status": "NOTRUN", "cause": "GPU0 lock unavailable", "required": 192, "attempted": 0, "NOTRUN": 192})
        save("services-final.json", states())
        health("health-final")
        save("orchestration-exit.json", {"rc": 3, "invocations": 0})
        sys.exit(3)
    assert (BUILD / "HEAD").read_text().strip() == "4d85d3c2f94c0534d0294bb740ba4aadb3e51d71"
    assert digest(BUILD / "source-before.sha256") == "f695e28c34bc06e9102a09a555038557bcaed65fdb7f85399aba039d2c95cd02"
    assert digest(BUILD / "owned-before.sha256") == "ce845fd882a4aad8523faf1fe997c4e0d41331fdc76d3637fb4eb3dab52e1356"
    controls = [path for control in CONTROLS for path in control.rglob("*") if path.is_file()]
    sources = [BUILD / "src" / line.split("  ", 1)[1] for line in (BUILD / "source-before.sha256").read_text().splitlines()]
    receipt = [path for path in BUILD.iterdir() if path.is_file()]
    bound = controls + sources + receipt + list((BUILD / "bundle").rglob("*"))
    bound = [path for path in bound if path.is_file()]
    bound.append(Path("/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer"))
    before_hashes = {str(path): digest(path) for path in bound}
    save("preservation-before.json", before_hashes)
    expected_source = dict(line.split("  ", 1)[::-1] for line in (BUILD / "source-before.sha256").read_text().splitlines())
    assert all(before_hashes[str(BUILD / "src" / name)] == value for name, value in expected_source.items()), "full source build manifest changed"
    try:
        run()
        rc = 0
    except (AssertionError, OSError, subprocess.SubprocessError, ValueError, KeyError):
        (ROOT / "failure.txt").write_text(traceback.format_exc())
        if not (ROOT / "workload-started.json").exists():
            save("preflight-notrun.json", {"status": "NOTRUN", "required": 192, "attempted": 0, "NOTRUN": 192, "cause": traceback.format_exc()})
    finally:
        reap()
        restored = {}
        for unit in paused:
            result = subprocess.run(["systemctl", "--user", "start", unit], capture_output=True, text=True, timeout=120)
            restored[unit] = {"rc": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        healthy = False
        for attempt in range(90):
            healthy = health(f"health-after-{attempt:02}")
            if healthy:
                break
            time.sleep(2)
        after = states()
        save("services-after.json", after)
        initial = json.loads((ROOT / "services-before.json").read_text()) if (ROOT / "services-before.json").exists() else after
        exact_states = all(after[unit][key] == initial[unit][key] for unit in UNITS for key in ["ActiveState", "SubState"])
        save("cleanup.json", {"owned_groups_reaped_before_restore": True, "restored": restored, "health200": healthy, "exact_states_restored": exact_states})
        after_hashes = {str(path): digest(path) for path in bound}
        save("preservation-after.json", after_hashes)
        save("preservation-check.json", {"passed": before_hashes == after_hashes, "files": len(bound)})
        rc = rc if healthy and exact_states and before_hashes == after_hashes else 2
        save("orchestration-exit.json", {"rc": rc, "strict_workload_success_not_implied": True})
sys.exit(rc)
