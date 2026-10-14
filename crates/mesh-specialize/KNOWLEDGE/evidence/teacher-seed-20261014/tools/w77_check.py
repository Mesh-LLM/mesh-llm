#!/usr/bin/env python3
"""Validate w77 evidence, not performance or independently attested execution.

python3 w77_check.py pair --manifest PATH --out DIR --case CASE_ID
python3 w77_check.py final --manifest PATH --out DIR
Relative artifact paths resolve beside the manifest; tokens accepts PATH or @PATH.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Union

JSON = Union[None, bool, int, float, str, list["JSON"], dict[str, "JSON"]]
Document = dict[str, JSON]
ROLES: Final = ("baseline", "candidate")


@dataclass(frozen=True)
class InvalidEvidence(Exception):
    detail: str

    def __str__(self) -> str:
        return self.detail


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise InvalidEvidence(detail)


def mapping(value: JSON) -> Document:
    require(isinstance(value, dict), "expected JSON object")
    return value


def text(value: JSON) -> str:
    require(isinstance(value, str) and bool(value), "expected nonempty string")
    return value


def positive(value: JSON) -> int:
    require(type(value) is int and value > 0, "expected positive integer")
    return value


def ids(value: JSON) -> list[int]:
    require(isinstance(value, list), "expected token array")
    require(all(type(item) is int and 0 <= item <= 0xFFFFFFFF for item in value),
            "token IDs must be unsigned u32 integers")
    return [int(item) for item in value]


def unique_object(items: list[tuple[str, JSON]]) -> Document:
    result: Document = {}
    for key, value in items:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value: str) -> None:
    raise InvalidEvidence(f"non-finite JSON constant: {value}")


def finite_float(value: str) -> float:
    result = float(value)
    require(math.isfinite(result), f"non-finite JSON number: {value}")
    return result


def read_json(path: Path) -> Document:
    return mapping(json.loads(path.read_text(encoding="utf-8"),
                              object_pairs_hook=unique_object, parse_constant=reject_constant,
                              parse_float=finite_float))


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_hash(tokens: list[int]) -> str:
    return hashlib.sha256(b"".join(struct.pack("<I", token) for token in tokens)).hexdigest()


def equal(actual: JSON, expected: JSON, label: str) -> None:
    require(type(actual) is type(expected) and actual == expected,
            f"{label}: {actual!r} != {expected!r}")


def artifact(root: Path, entry: Document, key: str) -> Path:
    name = text(entry.get(key))
    path = root / (name[1:] if key == "tokens" and name.startswith("@") else name)
    expected = text(entry.get("sha256" if key == "path" else key + "_sha256"))
    require(re.fullmatch(r"[0-9a-f]{64}", expected) is not None, f"invalid {key} SHA256")
    equal(file_hash(path), expected, f"{path} SHA256")
    return path


def load_manifest(path: Path) -> Document:
    manifest = read_json(path)
    equal(manifest.get("schema"), "w77-revision-identity-v1", "manifest schema")
    mapping(manifest.get("model"))
    roles = mapping(manifest.get("roles"))
    for role in ROLES:
        text(mapping(roles.get(role)).get("revision"))
    cases = manifest.get("cases")
    require(isinstance(cases, list) and bool(cases), "missing cases")
    seen: set[str] = set()
    for raw in cases:
        case = mapping(raw)
        name = text(case.get("id"))
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) is not None,
                "unsafe case ID")
        require(name not in seen, f"duplicate case ID: {name}")
        seen.add(name)
        positive(case.get("prompt_tokens"))
        positive(case.get("output_tokens"))
        require(case.get("kv") in ("bf16", "fp8"), "unsupported kv")
        require(case.get("mode") in ("off", "mtp1", "mtp4"), "unsupported mode")
        text(case.get("tokens"))
        text(case.get("tokens_sha256"))
    return manifest


def verdict(schema: str) -> Document:
    return {"schema": schema, "status": "failed", "valid": False, "reasons": [],
            "first_mismatch": None, "sources": {}, "evidence": {}}


def write_verdict(path: Path, result: Document, reasons: list[str]) -> int:
    result.update(valid=not reasons, status="failed" if reasons else "passed", reasons=reasons)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return int(bool(reasons))


def check_role(report: Document, receipt: Document, expected: Document) -> list[int]:
    for key in ("rc", "revision", "xtask_sha256", "ptx_sha256", "tokens_sha256", "kv", "mode"):
        equal(receipt.get(key), expected[key], f"receipt {key}")
    equal(report.get("completed"), True, "completed")
    require("error" not in report or report["error"] is None, "report error present")
    if "status" in report:
        equal(report["status"], "completed", "status")
    equal(report.get("ptx_sha256"), expected["ptx_sha256"], "report PTX SHA256")
    equal(mapping(report.get("model_source")).get("source_sha256"),
          expected["model_sha256"], "report model SHA256")
    equal(ids(report.get("prompt_token_ids")), expected["input"], "prompt IDs")
    equal(report.get("prompt_tokens"), expected["prompt_tokens"], "prompt_tokens")
    equal(report.get("fixed_output_tokens"), expected["output_tokens"], "fixed_output_tokens")
    equal(report.get("repetition_count"), 1, "repetition_count")
    equal(report.get("speculation_mode"), expected["mode"], "speculation_mode")
    forward = mapping(mapping(report.get("execution")).get("stream_forward"))
    equal(forward.get("kv_dtype"), expected["kv"], "kv_dtype")
    positive(report.get("configured_capacity"))
    repetitions = report.get("repetitions")
    require(isinstance(repetitions, list) and len(repetitions) == 1, "expected one repetition")
    repetition = mapping(repetitions[0])
    generated = ids(repetition.get("generated_token_ids"))
    equal(len(generated), expected["output_tokens"], "generated count")
    if text(expected["mode"]).startswith("mtp"):
        equal(mapping(repetition.get("speculation")).get("verify_argmax_chain_equal"),
              True, "verify_argmax_chain_equal")
    return generated


def pair(manifest_path: Path, out: Path, case_id: str) -> Document:
    result = verdict("w77-pair-v1")
    result["case"] = case_id
    sources: Document = {"manifest": str(manifest_path)}
    evidence: Document = {}
    reasons: list[str] = []
    result.update(sources=sources, evidence=evidence)
    try:
        manifest = load_manifest(manifest_path)
        cases = manifest["cases"]
        case = next((mapping(raw) for raw in cases if mapping(raw)["id"] == case_id), None)
        require(case is not None, f"unknown case: {case_id}")
        model = mapping(manifest["model"])
        sources["model"] = str(artifact(manifest_path.parent, model, "path"))
        tokens_path = artifact(manifest_path.parent, case, "tokens")
        sources["tokens"] = str(tokens_path)
        raw_tokens = tokens_path.read_text(encoding="utf-8").strip().split(",")
        require(all(re.fullmatch(r"\s*[0-9]+\s*", token) for token in raw_tokens), "malformed tokens")
        tokens = ids([int(token) for token in raw_tokens])
        equal(len(tokens), case["prompt_tokens"], "input count")
        generated: dict[str, list[int]] = {}
        capacities: list[int] = []
        for role in ROLES:
            report_path, receipt_path = out / f"{case_id}.{role}.json", out / f"{case_id}.{role}.run.json"
            sources[role] = {"report": str(report_path), "receipt": str(receipt_path)}
            try:
                identity = mapping(mapping(manifest["roles"])[role])
                report, receipt = read_json(report_path), read_json(receipt_path)
                evidence[role] = {"report": report, "receipt": receipt}
                for key in ("xtask", "ptx"):
                    mapping(sources[role])[key] = str(artifact(manifest_path.parent, identity, key))
                expected = dict(case, revision=identity["revision"],
                                xtask_sha256=identity["xtask_sha256"], ptx_sha256=identity["ptx_sha256"],
                                rc=0, input=tokens, model_sha256=model["sha256"])
                generated[role] = check_role(report, receipt, expected)
                mapping(evidence[role])["generated_sha256_le_u32"] = token_hash(generated[role])
                capacities.append(positive(report["configured_capacity"]))
            except (InvalidEvidence, OSError, UnicodeError, ValueError) as error:
                reasons.append(f"{role}: {error}")
        if len(capacities) == 2:
            if capacities[0] != capacities[1]:
                reasons.append(f"paired capacity: {capacities[0]} != {capacities[1]}")
        if len(generated) == 2:
            for index, (baseline, candidate) in enumerate(zip(generated["baseline"], generated["candidate"])):
                if baseline != candidate:
                    result["first_mismatch"] = {"index": index, "baseline": baseline, "candidate": candidate}
                    reasons.append("generated token arrays differ")
                    break
    except (InvalidEvidence, OSError, UnicodeError, ValueError) as error:
        reasons.append(str(error))
    write_verdict(out / f"{case_id}.pair.json", result, reasons)
    return result


def final(manifest_path: Path, out: Path) -> int:
    result = verdict("w77-result-v1")
    reasons: list[str] = []
    pairs: Document = {}
    result.update(sources={"manifest": str(manifest_path), "cleanup": str(out / "cleanup.json")}, evidence=pairs)
    try:
        manifest = load_manifest(manifest_path)
        for raw in manifest["cases"]:
            case_id = text(mapping(raw)["id"])
            try:
                prior = read_json(out / f"{case_id}.pair.json")
                equal(prior.get("schema"), "w77-pair-v1", "pair schema")
                equal(prior.get("case"), case_id, "pair case")
                equal(prior.get("valid"), True, "pair valid")
                equal(prior.get("status"), "passed", "pair status")
                equal(prior.get("reasons"), [], "pair reasons")
            except (InvalidEvidence, OSError, UnicodeError, ValueError) as error:
                reasons.append(f"{case_id}: {error}")
            fresh = pair(manifest_path, out, case_id)
            pairs[case_id] = fresh
            if fresh["valid"] is not True:
                reasons.append(f"{case_id}: fresh pair validation failed")
        cleanup = read_json(out / "cleanup.json")
        pairs["cleanup"] = cleanup
        was_active = cleanup.get("ninfer_was_active")
        require(type(was_active) is bool, "cleanup ninfer_was_active must be boolean")
        for key, expected in (("restored", True), ("health_http", 200 if was_active else 0),
                              ("owned_processes_stopped", True)):
            equal(cleanup.get(key), expected, f"cleanup {key}")
    except (InvalidEvidence, OSError, UnicodeError, ValueError) as error:
        reasons.append(str(error))
    return write_verdict(out / "result.json", result, reasons)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("pair", "final"):
        child = commands.add_parser(command)
        child.add_argument("--manifest", required=True, type=Path)
        child.add_argument("--out", required=True, type=Path)
        if command == "pair":
            child.add_argument("--case", required=True)
    args = parser.parse_args()
    if args.command == "pair":
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.case) is not None, "unsafe case ID")
        return int(pair(args.manifest, args.out, args.case)["valid"] is not True)
    return final(args.manifest, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
