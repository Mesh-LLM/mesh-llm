# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: python3 run.py, installed in the fresh recovery root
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

root = Path(__file__).resolve().parent
bundle = Path("/home/ndizazzo/dev/mesh/worktrees/native-request-20261017.trou4P")
model = Path("/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer")
units = ["ninfer-qwen38", "battlecity-comfy"]
cells = [{"name": f"depth{depth}-{graph}", "depth": depth, "graph": graph, "status": "NOTRUN"}
         for depth, graph in [(1, "auto"), (1, "off"), (4, "auto"), (4, "off")]]
owned: list[int] = []
paused: list[str] = []


def interrupted(signum: int, frame) -> None:
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, interrupted)
signal.signal(signal.SIGINT, interrupted)


def save(name: str, value) -> None:
    (root / name).write_text(json.dumps(value, indent=2) + "\n")


def command(args: list[str]) -> str:
    result = subprocess.run(args, capture_output=True, text=True, timeout=120, check=True)
    return result.stdout


def gpu_pids() -> list[int]:
    output = command(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    return [int(line) for line in output.splitlines() if line.strip()]


def health(name: str) -> bool:
    result = subprocess.run(["curl", "-sS", "--max-time", "10", "-o", str(root / (name + ".body")),
                             "-w", "%{http_code}", "http://127.0.0.1:1235/health"], capture_output=True, text=True)
    save(name + ".json", {"rc": result.returncode, "http_status": result.stdout, "stderr": result.stderr})
    return result.returncode == 0 and result.stdout == "200"


def reap_owned() -> None:
    for pgid in owned:
        members = []
        for entry in Path("/proc").iterdir():
            if entry.name.isdigit():
                try:
                    if os.getpgid(int(entry.name)) == pgid:
                        members.append(int(entry.name))
                except ProcessLookupError:
                    continue
        if members:
            os.killpg(pgid, signal.SIGKILL)
        save(f"cleanup-pgid-{pgid}.json", {"owned_pgid": pgid, "remaining_before_kill": members})
        for pid in members:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                continue


def run() -> int:
    assert json.loads((root / "provenance.json").read_text())["passed"] is True
    save("cells.json", cells)
    assert health("health-before")
    bindings = {}
    for path, expected in [
        (bundle / "candidate-bundle/xtask", "ac0dced59938437ed5910add8470d36141599e8f9bf78474f9f51131ece292c6"),
        (bundle / "candidate-bundle/probes.ptx", "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e"),
        (model, "74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82"),
    ]:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        bindings[str(path)] = {"sha256": digest, "bytes": path.stat().st_size}
        assert digest == expected, str(path)
    save("artifact-bindings.json", bindings)
    initial = {}
    for unit in units:
        initial[unit] = {key: value for key, value in (line.split("=", 1) for line in command([
            "systemctl", "--user", "show", unit, "-p", "ActiveState", "-p", "SubState", "-p", "MainPID", "-p", "ControlGroup"]).splitlines())}
    save("services-before.json", initial)
    before = gpu_pids()
    save("gpu-before.json", before)
    expected_pid = int(initial["ninfer-qwen38"]["MainPID"])
    assert before == [expected_pid] and expected_pid > 0, "GPU0 is not solely the expected NInfer service"
    save("expected-service-process.json", {"pid": expected_pid,
        "cmdline": Path(f"/proc/{expected_pid}/cmdline").read_bytes().decode().split("\0"),
        "cgroup": Path(f"/proc/{expected_pid}/cgroup").read_text()})
    assert initial["ninfer-qwen38"]["ControlGroup"] in Path(f"/proc/{expected_pid}/cgroup").read_text()
    for unit in units:
        if initial[unit]["ActiveState"] == "active":
            paused.append(unit)
            command(["systemctl", "--user", "stop", unit])
    exclusive = gpu_pids()
    save("gpu-exclusive.json", exclusive)
    assert exclusive == [], "GPU0 has an unexpected owner after service pause"
    prompt = json.loads((root / "prompt.json").read_text())
    csv = (root / "tokens.csv").read_text()
    assert csv == ",".join(map(str, prompt)) and 1 <= len(prompt) <= 512
    for cell in cells:
        name = cell["name"]
        env = {key: value for key, value in os.environ.items() if not key.startswith("MESH_SPECIALIZE_")}
        env.update(CUDA_VISIBLE_DEVICES="0", MESH_SPECIALIZE_KV_DTYPE="bf16",
                   MESH_SPECIALIZE_DECODE_GRAPH=cell["graph"], MESH_SPECIALIZE_VERIFY_GRAPH=cell["graph"])
        args = [str(bundle / "candidate-bundle/xtask"), "specialize", "qwen-stream-verify-check",
                "--artifact", str(model), "--tokens", csv, "--depth", str(cell["depth"]),
                "--ptx", str(bundle / "candidate-bundle/probes.ptx"), "--device", "0", "--output", str(root / (name + ".json"))]
        save(name + ".invocation.json", {"argv": args, "env": env, "cwd": str(bundle / "candidate"),
                                       "timeout_seconds": 900, "derived_capacity": len(prompt) + cell["depth"] + 1})
        cell["status"] = "RUNNING"
        save("cells.json", cells)
        with (root / (name + ".stdout")).open("wb") as stdout, (root / (name + ".stderr")).open("wb") as stderr:
            proc = subprocess.Popen(args, env=env, cwd=bundle / "candidate", stdout=stdout, stderr=stderr, start_new_session=True)
            owned.append(proc.pid)
            save("owned-pgids.json", owned)
            timed_out = False
            try:
                rc = proc.wait(timeout=900)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
        save(name + ".exit.json", {"rc": rc, "timed_out": timed_out})
        with (root / (name + ".check.json")).open("wb") as stdout, (root / (name + ".check.stderr")).open("wb") as stderr:
            check = subprocess.run([sys.executable, str(root / "check.py"), str(root / (name + ".json")), str(cell["depth"]), str(root / "prompt.json")], stdout=stdout, stderr=stderr, timeout=30)
        cell.update(status="PASS" if rc == 0 and check.returncode == 0 else "FAIL", rc=rc, checker_rc=check.returncode)
        save("cells.json", cells)
        if cell["status"] == "FAIL":
            return 1
    return 0


rc = 1
with Path("/tmp/mesh-specialize-gpu0.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rc = run()
    except (AssertionError, OSError, subprocess.SubprocessError, ValueError, KeyError):
        (root / "failure.txt").write_text(traceback.format_exc())
    finally:
        reap_owned()
        restored = {}
        for unit in paused:
            result = subprocess.run(["systemctl", "--user", "start", unit], capture_output=True, text=True, timeout=120)
            restored[unit] = {"rc": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
        save("cleanup.json", {"owned_pgids": owned, "restored": restored})
        healthy = False
        for attempt in range(60):
            healthy = health(f"health-after-{attempt:02}")
            if healthy:
                break
            time.sleep(2)
        save("services-after.json", {unit: command(["systemctl", "--user", "show", unit, "-p", "ActiveState", "-p", "SubState", "-p", "MainPID"]) for unit in units})
        save("task-exit.json", {"rc": rc if healthy else 2, "health200": healthy,
                                "native_mtp_admitted": False, "timing_claim": False})
        manifest = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in root.rglob("*") if path.is_file() and path.name != "manifest.json"}
        save("manifest.json", manifest)
sys.exit(rc if healthy else 2)
