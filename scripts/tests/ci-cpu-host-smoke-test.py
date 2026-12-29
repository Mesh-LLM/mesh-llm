#!/usr/bin/env python3
"""Exercise the portable smoke runner with a local stand-in host."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts" / "ci-cpu-host-smoke.py"
FAKE_HOST = """#!/usr/bin/env python3
import http.server
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
if args[:2] == ["runtime", "install"]:
    if os.getenv("FAKE_ADJACENT"):
        sys.exit("the adjacent runtime smoke must start with an empty cache")
    if os.getenv("FAKE_BUNDLE_DIR"):
        if args[args.index("--bundle-dir") + 1] != os.environ["FAKE_BUNDLE_DIR"]:
            sys.exit("wrong bundled runtime directory")
        if not (Path(os.environ["FAKE_BUNDLE_DIR"]) / "manifest.json").is_file():
            sys.exit("bundled runtime manifest missing")
    cache = Path(args[args.index("--cache-dir") + 1])
    runtime = cache / "0.80.3" / "fixture-cpu"
    runtime.mkdir(parents=True)
    (runtime / "manifest.json").write_text(json.dumps({
        "runtime": {"id": "fixture-cpu", "backend": {"kind": os.getenv("FAKE_BACKEND", "cpu")}}
    }))
    sys.exit(0)

if os.getenv("FAKE_ADJACENT"):
    assert not list(Path(os.environ["MESH_LLM_NATIVE_RUNTIME_CACHE_DIR"]).iterdir())
    assert os.environ["MESH_LLM_NO_RUNTIME_DOWNLOAD"] == "1"
    assert (Path(__file__).parent / "native-runtimes/fixture-cpu/manifest.json").is_file()

port = int(args[args.index("--port") + 1])
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = {"data": [{"id": "fixture-model"}]}
        self.reply(body)
    def do_POST(self):
        body = {"model": "fixture-model", "choices": [{"message": {"content": "Paris"}}],
                "usage": {"completion_tokens": 1}}
        self.reply(body)
    def reply(self, body):
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
    def log_message(self, *args):
        pass

http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""


def run(
    host: Path,
    model: Path,
    backend: str = "cpu",
    adjacent: bool = False,
    runtime_dir: Path | None = None,
) -> subprocess.CompletedProcess:
    command = [sys.executable, str(SMOKE), str(host), str(model)]
    if adjacent:
        command.append("--adjacent-runtime")
    if runtime_dir is not None:
        command += ["--runtime-dir", str(runtime_dir)]
    return subprocess.run(
        command,
        env={
            **os.environ,
            "FAKE_BACKEND": backend,
            "FAKE_ADJACENT": "1" if adjacent else "",
            "FAKE_BUNDLE_DIR": str(runtime_dir.resolve()) if runtime_dir is not None else "",
        },
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


def load_smoke():
    spec = importlib.util.spec_from_file_location("cpu_host_smoke", SMOKE)
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    return smoke


def check_cleanup_waits_for_a_locked_host() -> None:
    smoke = load_smoke()
    real_rmtree = shutil.rmtree
    attempts = []

    def locked_twice(path: str, **kwargs) -> None:
        attempts.append(path)
        if len(attempts) < 3:
            raise PermissionError(32, "the file is used by another process")
        real_rmtree(path, **kwargs)

    shutil.rmtree = locked_twice
    try:
        with smoke.work_directory() as temporary:
            (Path(temporary) / "mesh-llm.exe").write_bytes(b"host")
    finally:
        shutil.rmtree = real_rmtree
    if len(attempts) != 3 or Path(temporary).exists():
        raise AssertionError(f"cleanup did not retry a locked host: {attempts}")


def check_cleanup_clears_read_only_host() -> None:
    smoke = load_smoke()
    with tempfile.TemporaryDirectory() as temporary:
        host = Path(temporary) / "mesh-llm.exe"
        host.write_bytes(b"host")
        host.chmod(stat.S_IREAD)
        error = PermissionError("host is read-only")
        smoke.retry_read_only_file(os.unlink, host, (PermissionError, error, None))
        if host.exists():
            raise AssertionError("read-only host survived cleanup")


def main() -> None:
    check_cleanup_waits_for_a_locked_host()
    check_cleanup_clears_read_only_host()
    with tempfile.TemporaryDirectory(prefix="mesh-cpu-smoke-test-") as temporary:
        work = Path(temporary)
        host = work / "fake-host"
        host.write_text(FAKE_HOST, encoding="utf-8")
        host.chmod(0o755)
        model = work / "model.gguf"
        model.write_bytes(b"fixture")
        success = run(host, model)
        if success.returncode or "CPU host smoke OK" not in success.stdout:
            raise AssertionError(f"CPU fixture failed: {success.stdout}\n{success.stderr}")
        wrong_backend = run(host, model, "cuda")
        if wrong_backend.returncode == 0 or "expected one CPU runtime" not in wrong_backend.stderr:
            raise AssertionError(f"wrong backend was accepted: {wrong_backend.stdout}\n{wrong_backend.stderr}")
        runtime = work / "native-runtimes" / "fixture-cpu"
        runtime.mkdir(parents=True)
        (runtime / "manifest.json").write_text(
            '{"runtime":{"id":"fixture-cpu","backend":{"kind":"cpu"}}}', encoding="utf-8"
        )
        adjacent = run(host, model, adjacent=True)
        if adjacent.returncode or "CPU host smoke OK" not in adjacent.stdout:
            raise AssertionError(f"adjacent runtime fixture failed: {adjacent.stdout}\n{adjacent.stderr}")
        bundle = work / "bundle"
        bundle.mkdir()
        (bundle / "manifest.json").write_text("{}", encoding="utf-8")
        bundled = run(host, model, runtime_dir=bundle)
        if bundled.returncode or "CPU host smoke OK" not in bundled.stdout:
            raise AssertionError(f"bundled runtime fixture failed: {bundled.stdout}\n{bundled.stderr}")
    print("portable CPU host smoke: ok")


if __name__ == "__main__":
    main()
