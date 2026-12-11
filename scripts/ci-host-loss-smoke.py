#!/usr/bin/env python3
"""Kill the host serving a streamed chat completion and check what the caller gets.

Two serving hosts and a passive client join one private mesh. A streamed request
goes through the client; after a few content frames the host that serves it is
killed. The smoke passes when:

- the caller's stream ends within --end-within seconds of the kill (it never hangs);
- the stream is never presented as a complete answer: no `[DONE]` after a cut
  answer unless the answer was resumed to its end;
- a follow-up request through the client succeeds on the surviving host.

With --require-resume it also requires the cut answer to continue on the surviving
host to its end (Mesh-LLM/mesh-llm#2998); without it, the smoke records whether
that happened. It prints one JSON line with the measurements.
All nodes run in throwaway homes with ephemeral keys and no owner key.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import re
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
PORTS = {"host-a": (9387, 3181, 53667), "host-b": (9388, 3182, 53668), "client": (9389, 3183, 53669)}

PROMPT = "Count from 1 to 200, one number per line."


def get_json(url: str, body: dict | None = None, timeout: float = 10) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def node_environment(work: Path, name: str) -> dict[str, str]:
    env = os.environ.copy()
    for variable in ("MESH_LLM_NODE_KEY_PATH", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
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
    env.update({"MESH_LLM_EPHEMERAL_KEY": "1", "MESH_LLM_NO_UPDATE_CHECK": "1", "DO_NOT_TRACK": "1"})
    return env


def start(binary: Path, model: Path, device: str | None, work: Path, name: str, token: str | None) -> subprocess.Popen:
    api, console, bind = PORTS[name]
    command = [str(binary), "--log-format", "json"]
    if name == "client":
        command += ["client"]
    else:
        command += ["serve", "--model", str(model), "--no-draft", "--ctx-size", "4096", "--headless"]
        if device:
            command += ["--device", device]
    command += [
        "--port", str(api), "--console", str(console), "--bind-port", str(bind),
        "--owner-key", str(work / name / "home" / "no-owner-keystore.json"),
    ]
    if token:
        command += ["--join", token]
    log = (work / f"{name}.log").open("w", encoding="utf-8")
    return subprocess.Popen(
        command,
        env=node_environment(work, name),
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )


def alive(nodes: dict[str, subprocess.Popen], skip: str | None = None) -> None:
    for name, process in nodes.items():
        if name != skip and process.poll() is not None:
            raise RuntimeError(f"{name} node exited with {process.returncode}")


def wait_for_token(nodes: dict[str, subprocess.Popen], deadline: float) -> str:
    console = PORTS["host-a"][1]
    while time.monotonic() < deadline:
        alive(nodes)
        try:
            token = get_json(f"http://127.0.0.1:{console}/api/status").get("token")
            if token:
                return token
        except (OSError, URLError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError("host-a never published an invite token")


def client_model(nodes: dict[str, subprocess.Popen], deadline: float) -> str:
    """The model id once the client sees both hosts serving it."""
    api, console, _ = PORTS["client"]
    last = None
    while time.monotonic() < deadline:
        alive(nodes)
        try:
            ids = [m["id"] for m in get_json(f"http://127.0.0.1:{api}/v1/models").get("data", [])
                   if m.get("id") != "mesh"]
            peers = get_json(f"http://127.0.0.1:{console}/api/status").get("peers", [])
        except (OSError, URLError, ValueError):
            time.sleep(2)
            continue
        for model_id in ids:
            serving = sum(1 for peer in peers if model_id in (peer.get("hosted_models") or []))
            if serving != last:
                print(f"client sees {serving} host(s) serving {model_id}", flush=True)
                last = serving
            if serving >= 2:
                return model_id
        time.sleep(2)
    raise RuntimeError(f"the client never saw both hosts serving the model (last: {last})")


def streams_started(work: Path, name: str) -> int:
    log = work / f"{name}.log"
    return log.read_text(encoding="utf-8", errors="replace").count("request_stream_started")


def numbers(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"^\s*(\d+)\s*$", text, re.M)]


def cut_stream(nodes: dict[str, subprocess.Popen], work: Path, model_id: str, cut_after: int) -> dict:
    """Stream the prompt through the client and kill its host after `cut_after` content frames."""
    before = {name: streams_started(work, name) for name in ("host-a", "host-b")}
    connection = http.client.HTTPConnection("127.0.0.1", PORTS["client"][0], timeout=300)
    body = {"model": model_id, "stream": True, "max_tokens": 600, "temperature": 0,
            "messages": [{"role": "user", "content": PROMPT}]}
    connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"stream request failed with HTTP {response.status}")
    result = {"killed": None, "done": False, "error_frames": 0, "finish_reasons": []}
    text, frames, buffer, kill_time = "", 0, b"", None
    while True:
        try:
            chunk = response.read1(4096)
        except (OSError, http.client.HTTPException) as error:
            result["read_error"] = type(error).__name__
            break
        if not chunk:
            break
        buffer += chunk
        while b"\n\n" in buffer:
            frame, buffer = buffer.split(b"\n\n", 1)
            line = frame.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                result["done"] = True
                continue
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if "error" in event:
                result["error_frames"] += 1
            for choice in event.get("choices") or []:
                text += (choice.get("delta") or {}).get("content") or ""
                if choice.get("finish_reason"):
                    result["finish_reasons"].append(choice["finish_reason"])
            frames += 1
            if kill_time is None and frames >= cut_after:
                served = [name for name in before if streams_started(work, name) > before[name]]
                if len(served) != 1:
                    raise RuntimeError(f"cannot tell which host serves the stream: {served}")
                nodes[served[0]].kill()
                result["killed"] = served[0]
                result["numbers_before_kill"] = len(numbers(text))
                kill_time = time.monotonic()
    if kill_time is None:
        raise RuntimeError("the stream ended before the cut point")
    result["end_after_kill_s"] = round(time.monotonic() - kill_time, 2)
    counted = numbers(text)
    result["last_number"] = counted[-1] if counted else None
    result["resumed"] = resumed(counted, result["numbers_before_kill"], result["done"])
    return result


def resumed(counted: list[int], before_kill: int, done: bool) -> bool:
    """Whether the cut answer continued on another host. Frames the killed host had already
    sent can still arrive after the kill and add numbers, so they prove nothing; only the
    terminal [DONE], which a dead host can no longer send, over a gap-free count does."""
    gaps = [b for a, b in zip(counted, counted[1:]) if b != a + 1]
    return done and bool(counted) and len(counted) > before_kill and not gaps


def follow_up(model_id: str) -> tuple[str, float]:
    started = time.monotonic()
    reply = get_json(
        f"http://127.0.0.1:{PORTS['client'][0]}/v1/chat/completions",
        {"model": model_id, "max_tokens": 16, "temperature": 0,
         "messages": [{"role": "user", "content": "What is the capital of France?"}]},
        timeout=180,
    )
    content = reply.get("choices", [{}])[0].get("message", {}).get("content")
    if reply.get("object") != "chat.completion" or not content:
        raise RuntimeError(f"invalid follow-up completion: {reply}")
    return content, round(time.monotonic() - started, 2)


def check(result: dict, args: argparse.Namespace) -> list[str]:
    """What the caller got after the cut, against what the smoke requires."""
    problems = []
    if result["end_after_kill_s"] > args.end_within:
        problems.append(f"the stream ended {result['end_after_kill_s']} s after the kill (limit {args.end_within} s)")
    if result["done"] and not result["resumed"]:
        problems.append("a cut answer ended with [DONE], so the caller sees it as complete")
    if args.require_resume and not result["resumed"]:
        problems.append("the cut answer did not continue on the surviving host")
    return problems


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
    work = Path(tempfile.mkdtemp(prefix="mesh-host-loss-smoke-")).resolve()
    nodes: dict[str, subprocess.Popen] = {}
    try:
        start_time = time.monotonic()
        deadline = start_time + args.timeout
        nodes["host-a"] = start(args.binary, args.model, args.device, work, "host-a", None)
        token = wait_for_token(nodes, deadline)
        nodes["host-b"] = start(args.binary, args.model, args.device, work, "host-b", token)
        nodes["client"] = start(args.binary, args.model, None, work, "client", token)
        model_id = client_model(nodes, deadline)
        result = cut_stream(nodes, work, model_id, args.cut_after)
        alive(nodes, skip=result["killed"])
        content, seconds = follow_up(model_id)
        result.update({"follow_up_s": seconds, "follow_up": content})
        print(json.dumps(result), flush=True)
        problems = check(result, args)
        if problems:
            raise RuntimeError("; ".join(problems))
        print(f"host-loss smoke OK in {time.monotonic() - start_time:.0f} s"
              f" (resumed: {result['resumed']}, stream ended {result['end_after_kill_s']} s after the kill)")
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", type=Path, help="mesh-llm executable")
    parser.add_argument("model", type=Path, help="a small GGUF both hosts serve")
    parser.add_argument("--device", help="device for both hosts, such as CPU")
    parser.add_argument("--cut-after", type=int, default=12, help="content frames before the kill")
    parser.add_argument("--end-within", type=float, default=90,
                        help="seconds the caller may wait for its stream to end after the kill")
    parser.add_argument("--require-resume", action="store_true",
                        help="also require the cut answer to continue on the surviving host")
    parser.add_argument("--timeout", type=float, default=600, help="seconds until both hosts must serve")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    args.model = args.model.resolve()
    if not args.binary.is_file():
        raise SystemExit(f"mesh-llm executable not found: {args.binary}")
    if not args.model.is_file():
        raise SystemExit(f"model not found: {args.model}")
    smoke(args)


if __name__ == "__main__":
    main()
