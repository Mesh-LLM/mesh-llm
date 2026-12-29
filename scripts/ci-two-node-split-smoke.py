#!/usr/bin/env python3
"""Split one model across two MeshLLM serving nodes and send a request through it.

A seed node starts with `--split`, a worker joins it with the seed's invite
token, and the smoke passes only when the coordinating node, whichever one
wins the election, places stages on two distinct nodes and a chat completion
to the layer package comes back through it.
Both nodes run in throwaway homes with keys of their own and no owner key.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

# Loopback requests must never go through a proxy from the environment.
OPENER = build_opener(ProxyHandler({}))

# (API, console, QUIC bind) ports, away from the other smokes and a local node.
PORTS = {"seed": (9377, 3171, 53657), "worker": (9378, 3172, 53658)}


def get_json(url: str, body: dict | None = None, timeout: float = 10) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def node_environment(work: Path, name: str, shared_hf: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    for variable in ("MESH_LLM_EPHEMERAL_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        env.pop(variable, None)
    root = work / name
    for variable, path in (
        ("HOME", root / "home"),
        ("USERPROFILE", root / "home"),
        ("APPDATA", root / "appdata"),
        ("LOCALAPPDATA", root / "localappdata"),
        ("XDG_CACHE_HOME", root / "cache-home"),
        ("MESH_LLM_DATA_DIR", root / "data"),
        ("MESH_LLM_RUNTIME_ROOT", root / "runtime"),
        ("MESH_LLM_PLUGIN_DIR", root / "plugins"),
    ):
        path.mkdir(parents=True, exist_ok=True)
        env[variable] = str(path)
    # Both nodes read the layer package from one Hugging Face cache, which CI
    # restores between runs.
    env["HF_HOME"] = str(shared_hf or work / "hf")
    # A node started again under the same name keeps its identity.
    env["MESH_LLM_NODE_KEY_PATH"] = str(root / "node.key")
    env.update({"MESH_LLM_NO_UPDATE_CHECK": "1", "DO_NOT_TRACK": "1"})
    return env


def start(binary: Path, model: str, args: argparse.Namespace, work: Path, name: str, token: str | None) -> subprocess.Popen:
    api, console, bind = PORTS[name]
    command = [
        str(binary), "--log-format", "json", "serve",
        "--model", model, "--split", "--max-vram", str(args.max_vram),
        "--port", str(api), "--console", str(console), "--bind-port", str(bind),
        "--headless",
        "--owner-key", str(work / name / "home" / "no-owner-keystore.json"),
    ]
    if args.device:
        command += ["--device", args.device]
    if token:
        command += ["--join", token]
    log = (work / f"{name}.log").open("w", encoding="utf-8")
    return subprocess.Popen(
        command,
        env=node_environment(work, name, args.hf_home),
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )


def alive(nodes: dict[str, subprocess.Popen]) -> None:
    for name, process in nodes.items():
        if process.poll() is not None:
            raise RuntimeError(f"{name} node exited with {process.returncode}")


def wait_for_token(nodes: dict[str, subprocess.Popen], deadline: float) -> str:
    console = PORTS["seed"][1]
    while time.monotonic() < deadline:
        alive(nodes)
        try:
            token = get_json(f"http://127.0.0.1:{console}/api/status").get("token")
            if token:
                return token
        except (OSError, URLError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError("seed node never published an invite token")


def node_view(name: str) -> tuple[bool, list[str], list[str]]:
    """Whether a node serves as split coordinator, its stage owners and its models."""
    api, console, _ = PORTS[name]
    status = get_json(f"http://127.0.0.1:{console}/api/status")
    stages = get_json(f"http://127.0.0.1:{console}/api/runtime/stages")
    models = [model["id"] for model in get_json(f"http://127.0.0.1:{api}/v1/models").get("data", [])]
    owners = sorted({
        stage["node_id"]
        for topology in stages.get("topologies", [])
        for stage in topology.get("stages", [])
    })
    return status.get("node_state") == "serving" and bool(status.get("llama_ready")), owners, models


def wait_for_split(nodes: dict[str, subprocess.Popen], model_id: str, deadline: float) -> tuple[str, list[str]]:
    """The coordinating node and its stage owners once it serves `model_id` from
    two nodes. Either node can win the coordinator election, so both are read."""
    last = None
    while time.monotonic() < deadline:
        alive(nodes)
        views = {}
        for name in nodes:
            try:
                views[name] = node_view(name)
            except (OSError, URLError, ValueError):
                continue
        state = {name: (serving, len(owners), model_id in models) for name, (serving, owners, models) in views.items()}
        if state != last:
            print("nodes: " + "; ".join(
                f"{name} serving={s} stage owners={o} package listed={m}" for name, (s, o, m) in state.items()
            ), flush=True)
            last = state
        for name, (serving, owners, models) in views.items():
            # /v1/models also lists aliases such as `mesh`; the package itself must be there.
            if serving and len(owners) >= 2 and model_id in models:
                return name, owners
        time.sleep(5)
    raise RuntimeError(f"the model never served from two nodes (last: {last})")


def stop(nodes: dict[str, subprocess.Popen]) -> None:
    for process in nodes.values():
        if process.poll() is None:
            process.terminate()
    for process in nodes.values():
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)


def smoke(args: argparse.Namespace) -> None:
    work = Path(tempfile.mkdtemp(prefix="mesh-split-smoke-"))
    nodes: dict[str, subprocess.Popen] = {}
    try:
        start_time = time.monotonic()
        deadline = start_time + args.timeout
        nodes["seed"] = start(args.binary, args.model, args, work, "seed", None)
        token = wait_for_token(nodes, deadline)
        nodes["worker"] = start(args.binary, args.model, args, work, "worker", token)
        model_id = args.model.split("@", 1)[0]
        coordinator, owners = wait_for_split(nodes, model_id, deadline)
        reply = get_json(
            f"http://127.0.0.1:{PORTS[coordinator][0]}/v1/chat/completions",
            {"model": model_id, "max_tokens": 16, "temperature": 0,
             "messages": [{"role": "user", "content": "What is the capital of France?"}]},
            timeout=300,
        )
        alive(nodes)
        content = reply.get("choices", [{}])[0].get("message", {}).get("content")
        if reply.get("object") != "chat.completion" or not content:
            raise RuntimeError(f"invalid completion: {reply}")
        print(f"coordinator: {coordinator}")
        print(f"stage owners: {len(owners)} ({', '.join(owner[:12] for owner in owners)})")
        print(f"model: {model_id}")
        print(f"reply: {content}")
        print(f"two-node split smoke OK in {time.monotonic() - start_time:.0f} s")
    except Exception:
        for name in nodes:
            log = work / f"{name}.log"
            if log.exists():
                print(f"--- {name} log tail ---", file=sys.stderr)
                print(log.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
        raise
    finally:
        stop(nodes)
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="mesh-llm executable")
    parser.add_argument("model", help="a published layer package ref, pinned to a revision")
    parser.add_argument("--max-vram", type=float, default=3, help="memory budget per node in GB")
    parser.add_argument("--device", help="device for both nodes, such as CPU")
    parser.add_argument("--hf-home", type=Path, help="shared Hugging Face cache for both nodes")
    parser.add_argument("--timeout", type=float, default=900, help="seconds until both nodes must serve")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if args.hf_home:
        args.hf_home = args.hf_home.resolve()
    if not args.binary.is_file():
        raise SystemExit(f"mesh-llm executable not found: {args.binary}")
    smoke(args)


if __name__ == "__main__":
    main()
