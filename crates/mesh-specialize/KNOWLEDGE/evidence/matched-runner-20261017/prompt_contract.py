# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
# How to run: imported by stats.py; python3 stats.py --help.
"""Bind raw benchmark inputs to the single-turn chat requests available in the archive."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypedDict


class InputBinding(TypedDict):
    name: str
    length: int
    tokens: list[int]
    user_text: str
    rendered_prompt: str
    rendered_prompt_sha256: str


def render(user_text: str) -> str:
    # The Qwen chat template trims message content before rendering.
    return (f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bind_inputs(manifest, prompts):
    for entry in manifest:
        prompt = next(p for p in prompts if p["name"] == entry["name"])
        rendered = render(prompt["user_text"])
        if rendered != prompt["rendered_prompt"]:
            raise SystemExit(f"{entry['name']}: unsupported chat template")
        entry.update(tokens=prompt["tokens"], user_text=prompt["user_text"],
                     rendered_prompt=rendered, rendered_prompt_sha256=text_sha(rendered))
    return manifest


def matched_plan(args):
    source = json.loads(Path(args.source).read_text())
    inputs = {i["name"]: i for i in json.loads(Path(args.inputs).read_text())}
    names = args.names.split()
    if len(names) != 1:
        raise SystemExit("fresh-server plan requires exactly one input")
    entry = inputs[names[0]]
    original = next(r["body"] for r in source["requests"] if r["id"] == f"{names[0]}-r1")
    if original["messages"] != [{"role": "user", "content": entry["user_text"]}]:
        raise SystemExit("NInfer plan messages differ from frozen prompt")
    if original.get("chat_template_kwargs") != {"enable_thinking": False}:
        raise SystemExit("NInfer plan must disable thinking")
    body = dict(original, max_tokens=256, temperature=0, presence_penalty=0.0,
                frequency_penalty=0.0)
    # Match the bench's full prompt + short decode, not its timed 256-token request.
    warm_counts = {"mtp0": 2, "mtp1": 3, "mtp4": 6, "fastest": 6}
    warmup = dict(body, max_tokens=warm_counts[args.mode])
    rid = f"{names[0]}-rep{args.rep}"
    requests = [{"id": "warmup", "body": warmup}, {"id": rid, "body": body}]
    plan = dict(source, base_url=f"http://127.0.0.1:{args.port}/v1", requests=requests)
    cell_map = [dict(entry, id=rid, input_tokens=entry["length"], request_body=body,
                     warmup_output_tokens=warm_counts[args.mode])]
    return plan, cell_map


def check_ours_prompt(report, args) -> list[str]:
    entry = next(i for i in json.loads(Path(args.inputs).read_text()) if i["name"] == args.input_name)
    reasons = []
    if report.get("prompt_token_ids") != entry["tokens"]:
        reasons.append("ours prompt_token_ids differ from frozen input")
    manifest = json.loads((Path(args.inputs).parent.parent / "manifest.json").read_text())
    if report.get("ptx_sha256") != manifest["artifact_binding"]["ptx"]["sha256"]:
        reasons.append("ours report PTX hash differs from bound artifact")
    warmup = report.get("warmup") or {}
    if warmup.get("input_token_ids") != entry["tokens"]:
        reasons.append("ours warmup prompt IDs differ from frozen input")
    generated = warmup.get("generated_token_ids")
    if generated is not None and len(generated) != warmup.get("output_tokens"):
        reasons.append("ours warmup output count mismatch")
    return reasons


def check_ninfer_prompt(trial, entry) -> list[str]:
    reasons = []
    # trial JSON archives the actual request submitted by the baseline driver.
    request = trial.get("request", {})
    body = request.get("body", request)
    if body != entry["request_body"]:
        reasons.append("archived NInfer request differs from bound plan")
    if text_sha(render(entry["user_text"])) != entry["rendered_prompt_sha256"]:
        reasons.append("NInfer rendered prompt SHA mismatch")
    return reasons
