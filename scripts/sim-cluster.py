#!/usr/bin/env python3
"""Hermetic synthetic MeshLLM cluster launcher and smoke verifier.

Spawns one or more real `mesh-llm` binaries compiled with
`--features synthetic-runtime` using virtual hardware personas and zero-weight
`sim://` models. Every node runs in an isolated temporary HOME with ephemeral
ports, loopback-only QUIC discovery, disabled analytics, and guaranteed
process-tree cleanup on exit.

Examples:
  # Run the full multi-node + fault-injection + persona smoke suite
  python3 scripts/sim-cluster.py --smoke

  # Hold a 2-node heterogeneous cluster open for interactive agent testing
  python3 scripts/sim-cluster.py --preset hetero-2node --hold

  # Spawn a custom cluster
  python3 scripts/sim-cluster.py --hold \
    --node name=mac,role=serve,persona=mac-64gb-unified,model=sim://coder-32b \
    --node name=client,role=client,persona=cpu-only-16gb,join=mac
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO_ROOT / "target" / "debug" / (
    "mesh-llm.exe" if os.name == "nt" else "mesh-llm"
)


@dataclass
class NodeSpec:
    name: str
    role: str = "serve"  # "serve" or "client"
    persona: str = "24gb-rtx4090"
    model: str | None = "sim://qwen3-8b"
    join: str | None = None
    max_vram: str | None = None
    scenario: str | None = None
    headless: bool = True


@dataclass
class RunningNode:
    spec: NodeSpec
    api_port: int
    console_port: int
    bind_port: int
    home_dir: Path
    log_path: Path
    proc: subprocess.Popen[bytes]
    token: str = ""
    models: list[str] = field(default_factory=list)

    @property
    def api_url(self) -> str:
        return f"http://127.0.0.1:{self.api_port}"

    @property
    def console_url(self) -> str:
        return f"http://127.0.0.1:{self.console_port}"

    def manifest(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "role": self.spec.role,
            "persona": self.spec.persona,
            "model": self.spec.model,
            "pid": self.proc.pid,
            "api_url": self.api_url,
            "console_url": self.console_url,
            "sim_state_url": f"{self.console_url}/api/sim/state",
            "sim_fault_url": f"{self.console_url}/api/sim/fault",
            "token": self.token,
            "models": self.models,
            "log_path": str(self.log_path),
        }


def preset_nodes(preset: str) -> list[NodeSpec]:
    if preset == "single":
        return [
            NodeSpec(
                name="host",
                role="serve",
                persona="24gb-rtx4090",
                model="sim://qwen3-8b",
            )
        ]
    if preset == "host-client":
        return [
            NodeSpec(
                name="host",
                role="serve",
                persona="24gb-rtx4090",
                model="sim://qwen3-8b",
            ),
            NodeSpec(
                name="client",
                role="client",
                persona="cpu-only-16gb",
                model=None,
                join="host",
            ),
        ]
    if preset == "hetero-2node":
        return [
            NodeSpec(
                name="gpu8",
                role="serve",
                persona="8gb-rtx4060",
                model="sim://small-1b",
            ),
            NodeSpec(
                name="mac64",
                role="serve",
                persona="mac-64gb-unified",
                model="sim://coder-32b",
                join="gpu8",
            ),
        ]
    if preset == "failover-2host":
        return [
            NodeSpec(
                name="host-a",
                role="serve",
                persona="24gb-rtx4090",
                model="sim://qwen3-8b",
            ),
            NodeSpec(
                name="host-b",
                role="serve",
                persona="mac-64gb-unified",
                model="sim://qwen3-8b",
                join="host-a",
            ),
            NodeSpec(
                name="client",
                role="client",
                persona="cpu-only-16gb",
                model=None,
                join="host-a",
            ),
        ]
    raise ValueError(
        f"unknown preset '{preset}'; expected one of: single, host-client, hetero-2node, failover-2host"
    )


def parse_node_flag(raw: str) -> NodeSpec:
    kv: dict[str, str] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid --node segment '{item}', expected key=value")
        key, value = item.split("=", 1)
        kv[key.strip()] = value.strip()
    name = kv.get("name")
    if not name:
        raise ValueError("--node requires name=<id>")
    if not all(
        ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for ch in name
    ):
        raise ValueError(
            f"invalid node name '{name}'; use only letters, digits, '_' or '-'"
        )
    role = kv.get("role", "serve")
    if role not in ("serve", "client"):
        raise ValueError(f"invalid role '{role}'; expected serve or client")
    model = kv.get("model")
    if role == "serve" and not model:
        model = "sim://qwen3-8b"
    if role == "client":
        model = None
    headless = kv.get("headless", "true").lower() not in ("0", "false", "no")
    return NodeSpec(
        name=name,
        role=role,
        persona=kv.get("persona", "24gb-rtx4090"),
        model=model,
        join=kv.get("join"),
        max_vram=kv.get("max_vram"),
        scenario=kv.get("scenario"),
        headless=headless,
    )


def alloc_port(reserved: set[int]) -> int:
    for _ in range(64):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in reserved:
            reserved.add(port)
            return port
    raise RuntimeError("failed to allocate an ephemeral localhost port")


def clean_node_env(
    home: Path,
    persona: str,
    scenario: str | None = None,
) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MESH_", "SKIPPY_"))
    }
    home.mkdir(parents=True, exist_ok=True)
    runtime_root = home / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    # A config named with MESH_LLM_CONFIG must exist, or the node refuses to start.
    (home / "config.toml").touch()
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "MESH_LLM_HOME": str(home / ".mesh-llm"),
            "MESH_LLM_RUNTIME_ROOT": str(runtime_root),
            "MESH_LLM_CONFIG": str(home / "config.toml"),
            "MESH_LLM_PLUGIN_DIR": str(home / "plugins"),
            "MESH_LLM_NATIVE_RUNTIME_CACHE_DIR": str(home / "runtime-cache"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "XDG_CONFIG_HOME": str(home / "config"),
            "MESH_LLM_NO_DEFAULT_PLUGINS": "1",
            "MESH_LLM_NO_RUNTIME_DOWNLOAD": "1",
            "MESH_LLM_NO_UPDATE_CHECK": "1",
            "MESH_LLM_SIM_RUNTIME": scenario or "1",
            "MESH_LLM_SIM_HARDWARE": persona,
            "DO_NOT_TRACK": "1",
        }
    )
    return env


_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body) if body.strip() else None
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body) if body.strip() else body
        except json.JSONDecodeError:
            parsed = body
        return err.code, parsed


def http_stream_lines(
    url: str,
    payload: dict[str, Any],
    timeout: float = 20.0,
) -> tuple[int, list[str], str | None]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    lines: list[str] = []
    try:
        with _LOOPBACK_OPENER.open(req, timeout=timeout) as resp:
            status = resp.status
            while True:
                raw = resp.readline()
                if not raw:
                    break
                lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
            return status, lines, None
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        return err.code, [body], f"HTTP {err.code}"
    except Exception as err:  # noqa: BLE001
        return 0, lines, str(err)


def parse_sse_json_frames(lines: list[str]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if not payload or payload == "[DONE]":
            continue
        parsed = json.loads(payload)
        if isinstance(parsed, dict):
            frames.append(parsed)
    return frames


def tail_file(path: Path, max_lines: int = 80) -> str:
    if not path.is_file():
        return "<missing log>"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def stop_node(node: RunningNode, grace_secs: float = 5.0) -> None:
    proc = node.proc
    if os.name == "nt":
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
        except ProcessLookupError:
            return
        deadline = time.monotonic() + grace_secs
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass
        return

    pgid = proc.pid
    if proc.poll() is not None and not _process_group_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace_secs
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _process_group_alive(pgid):
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


class SimCluster:
    def __init__(self, binary: Path, specs: list[NodeSpec], work_root: Path) -> None:
        self.binary = binary
        self.specs = specs
        self.work_root = work_root
        self.nodes: dict[str, RunningNode] = {}
        self.ordered: list[RunningNode] = []
        self._reserved_ports: set[int] = set()

    def start(self, timeout_secs: float = 45.0) -> None:
        seen_folded: dict[str, str] = {}
        for spec in self.specs:
            folded = spec.name.casefold()
            if folded in seen_folded:
                prev = seen_folded[folded]
                if prev == spec.name:
                    raise RuntimeError(f"duplicate node name '{spec.name}'")
                raise RuntimeError(
                    f"node name '{spec.name}' collides with '{prev}' on case-insensitive filesystems"
                )
            seen_folded[folded] = spec.name

        for spec in self.specs:
            token = None
            if spec.join:
                target = self.nodes.get(spec.join)
                if not target or not target.token:
                    raise RuntimeError(
                        f"node '{spec.name}' requested join='{spec.join}', which is not started with an invite token"
                    )
                token = target.token
            node = self._launch_node(spec, token)
            self._wait_ready(node, timeout_secs=timeout_secs)

        if len(self.ordered) > 1:
            self._wait_cluster_converged(timeout_secs=timeout_secs)

    def _launch_node(self, spec: NodeSpec, join_token: str | None) -> RunningNode:
        api_port = alloc_port(self._reserved_ports)
        console_port = alloc_port(self._reserved_ports)
        bind_port = alloc_port(self._reserved_ports)
        home_dir = self.work_root / f"node-{spec.name}"
        log_path = self.work_root / f"node-{spec.name}.log"
        env = clean_node_env(home_dir, spec.persona, spec.scenario)

        args = [
            str(self.binary),
            "--log-format",
            "json",
            "--bind-ip",
            "127.0.0.1",
            "--bind-port",
            str(bind_port),
            "--mesh-discovery-mode",
            "mdns",
            spec.role,
        ]
        if spec.role == "serve":
            if spec.model:
                args += ["--model", spec.model]
            if spec.max_vram:
                args += ["--max-vram", spec.max_vram]
        if join_token:
            args += ["--join", join_token]
        args += ["--port", str(api_port), "--console", str(console_port)]
        if spec.headless:
            args.append("--headless")

        proc: subprocess.Popen[bytes] | None = None
        registered = False
        log_handle = log_path.open("wb")
        try:
            proc = subprocess.Popen(
                args,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name != "nt"),
            )
            node = RunningNode(
                spec=spec,
                api_port=api_port,
                console_port=console_port,
                bind_port=bind_port,
                home_dir=home_dir,
                log_path=log_path,
                proc=proc,
            )
            self.nodes[spec.name] = node
            self.ordered.append(node)
            registered = True
            return node
        except BaseException:
            if proc is not None and not registered:
                stop_node(
                    RunningNode(
                        spec=spec,
                        api_port=api_port,
                        console_port=console_port,
                        bind_port=bind_port,
                        home_dir=home_dir,
                        log_path=log_path,
                        proc=proc,
                    )
                )
            raise
        finally:
            log_handle.close()

    def _wait_ready(self, node: RunningNode, timeout_secs: float) -> None:
        deadline = time.monotonic() + timeout_secs
        while time.monotonic() < deadline:
            if node.proc.poll() is not None:
                raise RuntimeError(
                    f"node '{node.spec.name}' exited early with code {node.proc.returncode}\n"
                    f"--- log ---\n{tail_file(node.log_path)}"
                )
            try:
                status_code, status = http_json(f"{node.console_url}/api/status", timeout=2.0)
                if status_code == 200 and isinstance(status, dict):
                    node.token = status.get("token") or node.token
                    if node.spec.role == "client":
                        if status.get("peers") and self._refresh_models(node) and node.models:
                            return
                    elif status.get("llama_ready") and node.token:
                        if self._refresh_models(node) and node.models:
                            return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.25)

        raise RuntimeError(
            f"timed out waiting for node '{node.spec.name}' to become ready\n"
            f"--- log ---\n{tail_file(node.log_path)}"
        )

    def _refresh_models(self, node: RunningNode) -> bool:
        try:
            code, payload = http_json(f"{node.api_url}/v1/models", timeout=2.0)
            if code == 200 and isinstance(payload, dict):
                node.models = sorted(
                    entry["id"]
                    for entry in payload.get("data", [])
                    if isinstance(entry, dict) and entry.get("id")
                )
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def _wait_cluster_converged(self, timeout_secs: float) -> None:
        expected_models = sorted(
            {m for n in self.ordered if n.spec.role == "serve" for m in n.models}
        )
        deadline = time.monotonic() + timeout_secs
        while time.monotonic() < deadline:
            all_good = True
            for node in self.ordered:
                if node.proc.poll() is not None:
                    raise RuntimeError(
                        f"node '{node.spec.name}' exited during convergence\n{tail_file(node.log_path)}"
                    )
                refreshed = self._refresh_models(node)
                if not refreshed or not set(expected_models).issubset(set(node.models)):
                    all_good = False
            if all_good:
                return
            time.sleep(0.25)
        details = {n.spec.name: n.models for n in self.ordered}
        raise RuntimeError(
            f"cluster models did not converge to {expected_models}; saw {details}"
        )

    def stop_all(self) -> None:
        for node in reversed(self.ordered):
            stop_node(node)


def run_cli(binary: Path, args: list[str], env: dict[str, str], timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(binary), *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def verify_personas_and_guardrails(binary: Path, work_root: Path) -> None:
    print("== 1. Verify hardware personas via `mesh-llm gpus --json`", file=sys.stderr)
    for persona, expected_count, expected_unified in [
        ("8gb-rtx4060", 1, False),
        ("mac-64gb-unified", 1, True),
        ("cpu-only-16gb", 0, False),
    ]:
        env = clean_node_env(work_root / f"gpus-{persona}", persona)
        res = run_cli(binary, ["gpus", "--json"], env)
        if res.returncode != 0:
            raise RuntimeError(f"`mesh-llm gpus --json` failed for {persona}: {res.stderr}")
        payload = json.loads(res.stdout)
        gpus = payload.get("gpus", [])
        if len(gpus) != expected_count:
            raise AssertionError(
                f"persona {persona}: expected {expected_count} GPUs, got {len(gpus)}: {payload}"
            )
        if expected_count > 0 and bool(gpus[0].get("unified_memory")) != expected_unified:
            raise AssertionError(
                f"persona {persona}: expected unified_memory={expected_unified}, got {gpus[0]}"
            )

    print("== 2. Verify safety guardrail blocks `--publish` for synthetic nodes", file=sys.stderr)
    env = clean_node_env(work_root / "guardrail-publish", "8gb-rtx4060")
    res = run_cli(
        binary,
        ["serve", "--publish", "--model", "sim://small-1b", "--headless"],
        env,
    )
    if res.returncode == 0:
        raise AssertionError("expected `--publish` with synthetic runtime to be rejected")
    combined = f"{res.stdout}\n{res.stderr}"
    if "--publish" not in combined:
        raise AssertionError(f"unexpected guardrail error message: {combined}")

    print("== 3. Verify capacity guardrail rejects 42 GB model on 8 GB persona (--max-vram 8)", file=sys.stderr)
    env = clean_node_env(work_root / "guardrail-capacity", "8gb-rtx4060")
    res = run_cli(
        binary,
        [
            "serve",
            "--local-model-only",
            "--model",
            "sim://llama-70b",
            "--max-vram",
            "8",
        ],
        env,
    )
    if res.returncode == 0:
        raise AssertionError("expected 42 GB synthetic model to exceed 8 GB capacity")
    combined = f"{res.stdout}\n{res.stderr}"
    if "local capacity" not in combined and "requires" not in combined:
        raise AssertionError(f"expected capacity rejection error, got: {combined}")


def verify_live_cluster(binary: Path, work_root: Path) -> dict[str, Any]:
    print("== 4. Launch heterogeneous 2-node QUIC mesh (8gb-rtx4060 + mac-64gb-unified)", file=sys.stderr)
    cluster = SimCluster(binary, preset_nodes("hetero-2node"), work_root / "cluster")
    try:
        cluster.start(timeout_secs=45.0)
        gpu8 = cluster.nodes["gpu8"]
        mac64 = cluster.nodes["mac64"]

        print("== 5. Verify cross-node QUIC routing (gpu8 -> mac64's sim-coder-32b)", file=sys.stderr)
        status, chat = http_json(
            f"{gpu8.api_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "sim-coder-32b",
                "messages": [{"role": "user", "content": "Verify cross-node routing"}],
                "stream": False,
            },
        )
        if status != 200:
            raise AssertionError(f"cross-node chat failed ({status}): {chat}")
        content = chat["choices"][0]["message"]["content"]
        if "mac-64gb-unified" not in content:
            raise AssertionError(f"expected reply from mac-64gb-unified persona, got: {content}")

        print("== 6. Verify OpenAI tool_calls -> tool result continuation", file=sys.stderr)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_sensor",
                    "parameters": {
                        "type": "object",
                        "properties": {"sensor_id": {"type": "string"}},
                    },
                },
            }
        ]
        status, turn1 = http_json(
            f"{gpu8.api_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "sim-small-1b",
                "messages": [{"role": "user", "content": "Read sensor"}],
                "tools": tools,
            },
        )
        if status != 200 or turn1["choices"][0]["finish_reason"] != "tool_calls":
            raise AssertionError(f"expected tool_calls turn, got ({status}): {turn1}")
        tool_call = turn1["choices"][0]["message"]["tool_calls"][0]
        status, turn2 = http_json(
            f"{gpu8.api_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "sim-small-1b",
                "messages": [
                    {"role": "user", "content": "Read sensor"},
                    turn1["choices"][0]["message"],
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": "sensor-ok-42",
                    },
                ],
                "tools": tools,
            },
        )
        if status != 200 or "sensor-ok-42" not in turn2["choices"][0]["message"]["content"]:
            raise AssertionError(f"tool continuation failed ({status}): {turn2}")

        print("== 7. Verify SSE streaming & live fault injection via /api/sim/fault", file=sys.stderr)
        code, lines, err = http_stream_lines(
            f"{gpu8.api_url}/v1/chat/completions",
            {
                "model": "sim-small-1b",
                "messages": [{"role": "user", "content": "Stream a short reply"}],
                "stream": True,
            },
        )
        if code != 200 or err or not any(line == "data: [DONE]" for line in lines):
            raise AssertionError(f"normal SSE stream failed (code={code}, err={err}): {lines}")

        # Inject one immediate failure on mac64 and verify failure + automatic recovery.
        code, state = http_json(
            f"{mac64.console_url}/api/sim/fault",
            method="POST",
            payload={
                "fail_next_requests": 1,
                "fail_error_kind": "unavailable",
                "fail_error_message": "injected-gpu-fault",
            },
        )
        if code != 200:
            raise AssertionError(f"/api/sim/fault failed ({code}): {state}")

        fail_status, fail_body = http_json(
            f"{mac64.api_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "sim-coder-32b",
                "messages": [{"role": "user", "content": "Should fail once"}],
            },
        )
        if fail_status < 500:
            raise AssertionError(f"expected injected 5xx error, got {fail_status}: {fail_body}")

        ok_status, _ = http_json(
            f"{mac64.api_url}/v1/chat/completions",
            method="POST",
            payload={
                "model": "sim-coder-32b",
                "messages": [{"role": "user", "content": "Should recover"}],
            },
        )
        if ok_status != 200:
            raise AssertionError(f"expected recovery after single fault, got {ok_status}")

        # Inject a mid-stream fault and confirm a structured SSE error chunk
        # is emitted and post-fault tokens are suppressed (skippy_serving still
        # appends a trailing `data: [DONE]` frame after structured stream errors).
        code, _ = http_json(
            f"{gpu8.console_url}/api/sim/fault",
            method="POST",
            payload={
                "override_reply": "alpha beta gamma delta epsilon",
                "fail_mid_stream_after_tokens": 2,
            },
        )
        if code != 200:
            raise AssertionError(f"mid-stream fault patch failed: {code}")

        fault_code, fault_lines, fault_err = http_stream_lines(
            f"{gpu8.api_url}/v1/chat/completions",
            {
                "model": "sim-small-1b",
                "messages": [{"role": "user", "content": "Trigger mid-stream fault"}],
                "stream": True,
            },
        )
        if fault_code != 200 or fault_err:
            raise AssertionError(
                f"mid-stream fault stream failed unexpectedly (code={fault_code}, err={fault_err}): {fault_lines}"
            )
        fault_frames = parse_sse_json_frames(fault_lines)
        error_messages = [
            str(frame["error"].get("message", ""))
            for frame in fault_frames
            if isinstance(frame.get("error"), dict)
        ]
        if not any("synthetic runtime injected mid-stream fault" in msg for msg in error_messages):
            raise AssertionError(
                f"mid-stream fault must emit structured SSE error event: {fault_lines}"
            )
        emitted_text = "".join(
            str(choice.get("delta", {}).get("content") or "")
            for frame in fault_frames
            for choice in (frame.get("choices") or [])
            if isinstance(choice, dict)
        )
        if "gamma" in emitted_text:
            raise AssertionError(
                f"mid-stream fault must stop before post-fault tokens: {fault_lines}"
            )

        # Inspect /api/sim/state counters on both nodes.
        _, gpu8_state = http_json(f"{gpu8.console_url}/api/sim/state")
        _, mac64_state = http_json(f"{mac64.console_url}/api/sim/state")
        if gpu8_state["counters"]["tool_call_requests"] < 2:
            raise AssertionError(f"unexpected gpu8 counters: {gpu8_state}")
        if mac64_state["counters"]["faulted_requests"] < 1:
            raise AssertionError(f"unexpected mac64 counters: {mac64_state}")

        return {
            "smoke": "passed",
            "nodes": [n.manifest() for n in cluster.ordered],
            "sim_states": {"gpu8": gpu8_state, "mac64": mac64_state},
        }
    finally:
        cluster.stop_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch or smoke-test a hermetic synthetic MeshLLM cluster."
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=Path(os.environ.get("MESH_LLM_BIN", str(DEFAULT_BINARY))),
        help="Path to mesh-llm binary built with --features synthetic-runtime",
    )
    parser.add_argument(
        "--preset",
        default="hetero-2node",
        choices=["single", "host-client", "hetero-2node", "failover-2host"],
        help="Built-in cluster topology preset (ignored if --node is passed)",
    )
    parser.add_argument(
        "--node",
        action="append",
        default=[],
        help="Custom node spec: name=ID,role=serve|client,persona=NAME,model=sim://...,join=PEER",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run the full persona, guardrail, cross-node routing, tool-call, and fault smoke suite",
    )
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Print cluster manifest JSON and keep running until EOF on stdin or SIGINT/SIGTERM",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Startup readiness timeout in seconds",
    )
    args = parser.parse_args(argv)

    binary = args.binary.resolve()
    if not binary.is_file():
        print(
            f"Error: mesh-llm binary not found at {binary}. Build it with `just build-sim`.",
            file=sys.stderr,
        )
        return 2

    def _handle_signal(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    with tempfile.TemporaryDirectory(prefix="mesh-sim-cluster-") as tmp:
        work_root = Path(tmp)
        if args.smoke:
            verify_personas_and_guardrails(binary, work_root)
            report = verify_live_cluster(binary, work_root)
            print(json.dumps(report, indent=2))
            return 0

        specs = [parse_node_flag(raw) for raw in args.node] if args.node else preset_nodes(args.preset)
        cluster = SimCluster(binary, specs, work_root)

        try:
            cluster.start(timeout_secs=args.timeout)
            manifest = {
                "preset": None if args.node else args.preset,
                "nodes": [n.manifest() for n in cluster.ordered],
            }
            print(json.dumps(manifest, indent=2), flush=True)
            if args.hold:
                try:
                    sys.stdin.read()
                except KeyboardInterrupt:
                    pass
        finally:
            cluster.stop_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
