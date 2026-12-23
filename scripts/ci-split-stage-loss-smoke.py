#!/usr/bin/env python3
"""Kill one stage of a split model in the middle of a streamed answer, then bring it back.

Two serving nodes split one published layer package, as in the two-node split
smoke (whose node helpers this reuses). A streamed request goes to the node that
coordinates the split; after a few content frames the other stage owner is
killed. The smoke passes when:

- the caller's stream ends within --end-within seconds of the kill (it never hangs);
- the cut answer is never presented as complete: no finish reason, and a `[DONE]`
  only after an error frame that tells the caller the answer failed;
- the coordinator keeps the model available: a request succeeds again within
  --recover-within seconds of the kill, through a local fallback;
- the killed node starts again and joins the coordinator, and within --return-within
  seconds the model serves from both nodes and answers a request.

The limits are wide on purpose: they hold on main today and can tighten as stage
loss detection gets faster (Mesh-LLM/mesh-llm#3351). It prints one JSON line with
the measurements. Both nodes run in throwaway homes with keys of their own and no
owner key.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError

SPEC = importlib.util.spec_from_file_location(
    "two_node_split_smoke", Path(__file__).resolve().with_name("ci-two-node-split-smoke.py")
)
SPLIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SPLIT)

PROMPT = "Count from 1 to 100, one number per line, nothing else."


def numbers(text: str) -> list[int]:
    return [int(value) for value in re.findall(r"^\s*(\d+)\s*$", text, re.M)]


def read_frames(buffer: bytes) -> tuple[list[str], bytes]:
    """Complete server-sent `data:` payloads in `buffer`, and the incomplete rest."""
    payloads = []
    while b"\n\n" in buffer:
        frame, buffer = buffer.split(b"\n\n", 1)
        line = frame.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            payloads.append(line[5:].strip())
    return payloads, buffer


def take(result: dict, data: str) -> str:
    """Record one SSE payload in `result` and return the content it carries.

    `error_before_done` is fixed when [DONE] arrives, so an error frame sent after
    [DONE] cannot make a stream that closed as if complete look like a reported failure."""
    if data == "[DONE]":
        if not result["done"]:
            result["error_before_done"] = result["error_frames"] > 0
        result["done"] = True
        return ""
    try:
        event = json.loads(data)
    except ValueError:
        return ""
    if "error" in event:
        result["error_frames"] += 1
    content = ""
    for choice in event.get("choices") or []:
        content += (choice.get("delta") or {}).get("content") or ""
        if choice.get("finish_reason"):
            result["finish_reasons"].append(choice["finish_reason"])
    return content


def cut_stream(api: int, model_id: str, cut_after: int, victim: subprocess.Popen) -> dict:
    """Stream the prompt from `api` and kill `victim` after `cut_after` content frames."""
    connection = http.client.HTTPConnection("127.0.0.1", api, timeout=300)
    body = {"model": model_id, "stream": True, "max_tokens": 600, "temperature": 0,
            "messages": [{"role": "user", "content": PROMPT}]}
    connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        raise RuntimeError(f"stream request failed with HTTP {response.status}")
    result = {"done": False, "error_before_done": False, "error_frames": 0, "finish_reasons": []}
    text, frames, buffer, kill_time = "", 0, b"", None
    while True:
        try:
            chunk = response.read1(4096)
        except (OSError, http.client.HTTPException) as error:
            result["read_error"] = type(error).__name__
            break
        if not chunk:
            break
        payloads, buffer = read_frames(buffer + chunk)
        for data in payloads:
            content = take(result, data)
            if not content:
                continue
            text += content
            frames += 1
            if kill_time is None and frames >= cut_after:
                victim.kill()
                kill_time = time.monotonic()
                result["numbers_before_kill"] = len(numbers(text))
    if kill_time is None:
        raise RuntimeError("the stream ended before the cut point")
    # Raw seconds: the limits compare against these, so round only for display.
    result["end_after_kill_s"] = time.monotonic() - kill_time
    result["kill_time"] = kill_time
    return result


def recover(api: int, model_id: str, kill_time: float, limit: float) -> tuple[str | None, float, int]:
    """Retry a short request on the coordinator until one succeeds or `limit` seconds
    after the kill pass. Returns the reply (None if none came), the seconds from the
    kill to that reply, and the attempts made."""
    attempts = 0
    while (left := limit - (time.monotonic() - kill_time)) > 0:
        attempts += 1
        try:
            reply = SPLIT.get_json(
                f"http://127.0.0.1:{api}/v1/chat/completions",
                {"model": model_id, "max_tokens": 16, "temperature": 0,
                 "messages": [{"role": "user", "content": "What is the capital of France?"}]},
                timeout=max(1.0, min(60.0, left)),
            )
            content = reply.get("choices", [{}])[0].get("message", {}).get("content")
            if reply.get("object") == "chat.completion" and content:
                return content, time.monotonic() - kill_time, attempts
        except (OSError, URLError, HTTPError, ValueError):
            pass
        time.sleep(2)
    return None, time.monotonic() - kill_time, attempts


def return_to_split(nodes: dict, coordinator: str, victim: str, args: argparse.Namespace, work: Path) -> dict:
    """Start the killed node again and wait until the coordinator hands the model
    back to the split and a request gets an answer from it."""
    model_id = args.model.split("@", 1)[0]
    _, owners, _ = SPLIT.node_view(coordinator)
    if len(owners) > 1:
        raise RuntimeError("the coordinator still lists the lost split after its local fallback")
    invite = SPLIT.get_json(f"http://127.0.0.1:{SPLIT.PORTS[coordinator][1]}/api/status")["token"]
    restart_time = time.monotonic()
    nodes[victim] = SPLIT.start(args.binary, args.model, args, work, victim, invite)
    name, _ = SPLIT.wait_for_split(nodes, model_id, restart_time + args.return_within)
    seconds = time.monotonic() - restart_time
    content, _, _ = recover(SPLIT.PORTS[name][0], model_id, time.monotonic(), args.recover_within)
    if content is None:
        raise RuntimeError("the split came back but answers no request")
    return {"returned_after_restart_s": seconds, "returned_reply": content}


def check(result: dict, args: argparse.Namespace) -> list[str]:
    """What the caller got after the cut, against what the smoke requires."""
    problems = []
    if result["end_after_kill_s"] > args.end_within:
        problems.append(f"the stream ended {result['end_after_kill_s']:.2f} s after the kill (limit {args.end_within} s)")
    if result["finish_reasons"] or (result["done"] and not result["error_before_done"]):
        problems.append("the cut answer ended as if complete (a finish reason, or [DONE] without an error before it)")
    if result.get("recovered") is None or result["recover_after_kill_s"] > args.recover_within:
        problems.append(f"no request succeeded within {args.recover_within} s of the kill")
    return problems


def smoke(args: argparse.Namespace) -> None:
    work = Path(tempfile.mkdtemp(prefix="mesh-split-stage-loss-")).resolve()
    nodes: dict[str, subprocess.Popen] = {}
    try:
        start_time = time.monotonic()
        deadline = start_time + args.timeout
        nodes["seed"] = SPLIT.start(args.binary, args.model, args, work, "seed", None)
        token = SPLIT.wait_for_token(nodes, deadline)
        nodes["worker"] = SPLIT.start(args.binary, args.model, args, work, "worker", token)
        model_id = args.model.split("@", 1)[0]
        coordinator, _ = SPLIT.wait_for_split(nodes, model_id, deadline)
        victim = "worker" if coordinator == "seed" else "seed"
        api = SPLIT.PORTS[coordinator][0]
        result = {"coordinator": coordinator, "killed": victim}
        result.update(cut_stream(api, model_id, args.cut_after, nodes[victim]))
        nodes[victim].wait(timeout=15)
        SPLIT.alive({coordinator: nodes[coordinator]})
        kill_time = result.pop("kill_time")
        content, seconds, attempts = recover(api, model_id, kill_time, args.recover_within)
        result.update({"recovered": content, "recover_after_kill_s": seconds, "recover_attempts": attempts})
        problems = check(result, args)
        if not problems:
            result.update(return_to_split(nodes, coordinator, victim, args, work))
        print(json.dumps(result), flush=True)
        if problems:
            raise RuntimeError("; ".join(problems))
        print(f"split stage-loss smoke OK in {time.monotonic() - start_time:.0f} s"
              f" (stream ended {result['end_after_kill_s']:.2f} s after the kill,"
              f" served again after {seconds:.2f} s,"
              f" split again {result['returned_after_restart_s']:.2f} s after the restart)")
    except Exception:
        for name in nodes:
            log = work / f"{name}.log"
            if log.exists():
                print(f"--- {name} log tail ---", file=sys.stderr)
                print(log.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
        raise
    finally:
        SPLIT.stop(nodes)
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", type=Path, help="mesh-llm executable")
    parser.add_argument("model", help="a published layer package ref, pinned to a revision")
    parser.add_argument("--max-vram", type=float, default=3, help="memory budget per node in GB")
    parser.add_argument("--device", help="device for both nodes, such as CPU")
    parser.add_argument("--hf-home", type=Path, help="shared Hugging Face cache for both nodes")
    parser.add_argument("--cut-after", type=int, default=12, help="content frames before the kill")
    parser.add_argument("--end-within", type=float, default=60,
                        help="seconds the caller may wait for its stream to end after the kill")
    parser.add_argument("--recover-within", type=float, default=180,
                        help="seconds after the kill until a request must succeed again")
    parser.add_argument("--return-within", type=float, default=300,
                        help="seconds after the restart until the model must serve from both nodes again")
    parser.add_argument("--timeout", type=float, default=900, help="seconds until both nodes must serve")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        raise SystemExit(f"mesh-llm executable not found: {args.binary}")
    if args.hf_home:
        args.hf_home = args.hf_home.resolve()
    smoke(args)


if __name__ == "__main__":
    main()
