#!/usr/bin/env python3
"""Exercise the two-node split smoke with a local stand-in for mesh-llm."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "scripts" / "ci-two-node-split-smoke.py"
# One fake binary plays both nodes. The worker (started with --join) leaves a
# marker; the coordinator (FAKE_COORDINATOR: seed or worker) serves and lists a
# second stage owner only once the marker exists and FAKE_OWNERS asks for two.
# The other node stands by with no topology, as a real non-coordinator does.
FAKE_MESH = """#!/usr/bin/env python3
import http.server
import json
import os
from pathlib import Path
import sys

args = sys.argv[1:]
assert "--split" in args and "--owner-key" in args and "MESH_LLM_EPHEMERAL_KEY" not in os.environ
assert Path(os.environ["MESH_LLM_NODE_KEY_PATH"]).parent.is_dir()
api = int(args[args.index("--port") + 1])
console = int(args[args.index("--console") + 1])
marker = Path(os.environ["FAKE_DIR"]) / "worker-joined"
role = "worker" if "--join" in args else "seed"
coordinator = role == os.environ["FAKE_COORDINATOR"]
if "--join" in args:
    assert args[args.index("--join") + 1] == "fixture-token"
    marker.write_text("joined")

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/api/status":
            self.reply({"token": "fixture-token", "node_state": "serving" if coordinator else "standby",
                        "llama_ready": coordinator})
        elif self.path == "/api/runtime/stages":
            owners = ["seed-node"] if coordinator else []
            if coordinator and marker.exists() and os.environ["FAKE_OWNERS"] == "2":
                owners.append("worker-node")
            self.reply({"topologies": [{"stages": [{"node_id": owner} for owner in owners]}]})
        else:
            self.reply({"data": [{"id": "mesh"}, {"id": "fixture/layers"}]})
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert request["model"] == "fixture/layers", request["model"]
        self.reply({"object": "chat.completion", "choices": [{"message": {"content": "Paris"}}]})
    def reply(self, body):
        payload = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
    def log_message(self, *args):
        pass

import threading
for port in (console, api):
    server = http.server.HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
threading.Event().wait()
"""


def run(mesh: Path, work: Path, owners: str, timeout: str, coordinator: str = "seed") -> subprocess.CompletedProcess:
    marker = work / "worker-joined"
    marker.unlink(missing_ok=True)
    return subprocess.run(
        [sys.executable, str(SMOKE), str(mesh), "fixture/layers@rev", "--timeout", timeout],
        env={**os.environ, "FAKE_DIR": str(work), "FAKE_OWNERS": owners, "FAKE_COORDINATOR": coordinator},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="mesh-split-smoke-test-") as temporary:
        work = Path(temporary)
        mesh = work / "fake-mesh-llm"
        mesh.write_text(FAKE_MESH, encoding="utf-8")
        mesh.chmod(0o755)
        split = run(mesh, work, "2", "30")
        if split.returncode or "two-node split smoke OK" not in split.stdout:
            raise AssertionError(f"two-owner fixture failed: {split.stdout}\n{split.stderr}")
        worker_led = run(mesh, work, "2", "30", coordinator="worker")
        if worker_led.returncode or "coordinator: worker" not in worker_led.stdout:
            raise AssertionError(f"worker-coordinated fixture failed: {worker_led.stdout}\n{worker_led.stderr}")
        one_node = run(mesh, work, "1", "8")
        if one_node.returncode == 0 or "never served from two nodes" not in one_node.stderr:
            raise AssertionError(f"a one-node topology was accepted: {one_node.stdout}\n{one_node.stderr}")
    print("two-node split smoke: ok")


if __name__ == "__main__":
    main()
