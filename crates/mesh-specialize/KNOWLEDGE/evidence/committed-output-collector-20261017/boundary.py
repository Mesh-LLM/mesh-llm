"""Strict JSON input boundary and accepted-output value types."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, TypeAlias

Json: TypeAlias = 'None | bool | int | float | str | list[Json] | dict[str, Json]'


@dataclass(frozen=True, slots=True)
class Invalid(ValueError):
    field: str

    def __str__(self) -> str:
        return f"invalid or inconsistent {self.field}"


def require(condition: bool, field: str) -> None:
    if not condition:
        raise Invalid(field)


def integer(value: Json, field: str, upper: int = 40960) -> int:
    require(type(value) is int, field)
    assert isinstance(value, int)
    require(0 <= value <= upper, field)
    return value


def number(value: Json, field: str) -> float:
    require(type(value) in (int, float), field)
    assert isinstance(value, (int, float))
    require(-1e300 <= value <= 1e300, field)
    result = float(value)
    require(math.isfinite(result) and result >= 0, field)
    return result


def text(value: Json, field: str) -> str:
    require(isinstance(value, str) and bool(value), field)
    assert isinstance(value, str)
    return value


def array(value: Json, field: str) -> list[Json]:
    require(isinstance(value, list), field)
    assert isinstance(value, list)
    return value


@dataclass(frozen=True, slots=True)
class Node:
    fields: dict[str, Json]

    @classmethod
    def parse(cls, value: Json) -> Node:
        require(isinstance(value, dict), "JSON object")
        assert isinstance(value, dict)
        return cls(value)

    def get(self, key: str) -> Json:
        require(key in self.fields, key)
        return self.fields[key]

    def child(self, key: str) -> Node:
        return Node.parse(self.get(key))

    def count(self, key: str) -> int:
        return integer(self.get(key), key)

    def equal(self, key: str, expected: Json) -> None:
        value = self.get(key)
        require(type(value) is type(expected) and value == expected, key)


def pairs(entries: list[tuple[str, Json]]) -> dict[str, Json]:
    result: dict[str, Json] = {}
    for key, value in entries:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def constant(value: str) -> NoReturn:
    raise Invalid(f"JSON constant {value}")


def loads(raw: str) -> Json:
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant, parse_float=finite_float)


def finite_float(raw: str) -> float:
    value = float(raw)
    require(math.isfinite(value), 'finite JSON number')
    return value


def same(left: Json, right: Json) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


@dataclass(frozen=True, slots=True)
class Source:
    path: str
    sha256: str
    raw: str

    @classmethod
    def read(cls, path: Path) -> Source:
        with path.open('rb') as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        require(len(data) <= 16 * 1024 * 1024, "source size <=16 MiB")
        return cls(str(path), hashlib.sha256(data).hexdigest(), data.decode('utf-8'))

    def node(self) -> Node:
        return Node.parse(loads(self.raw))


@dataclass(frozen=True, slots=True)
class Expectation:
    mode: str
    kv: str
    capacity: int
    prompt_tokens: int
    requested_output_tokens: int
    bindings: Node

    @classmethod
    def parse(cls, node: Node, engine: str) -> Expectation:
        common = {'mode', 'kv', 'capacity', 'prompt_tokens', 'requested_output_tokens'}
        extra = {'prompt_token_ids_sha256_le_u32', 'model_sha256', 'ptx_sha256'}
        if engine == 'ninfer':
            extra = {'trial_id', 'request_id', 'server_instance_id'}
        require(set(node.fields) == common | extra, "expectation keys")
        mode, kv = text(node.get('mode'), 'mode'), text(node.get('kv'), 'kv')
        require(mode in ('off', 'mtp1', 'mtp4') and kv in ('bf16', 'fp8'), 'mode/kv')
        cap, prompt, output = (node.count(k) for k in
                               ('capacity', 'prompt_tokens', 'requested_output_tokens'))
        require(1 <= prompt <= 32767 and 1 <= output <= 512 and
                prompt + output - 1 <= cap, 'expectation counts/capacity')
        if engine == 'ours':
            require(output >= 2, 'ours requested output >=2')
            for key in extra:
                digest = text(node.get(key), key)
                require(len(digest) == 64 and all(c in '0123456789abcdef' for c in digest), key)
        else:
            require(1 <= integer(node.get('request_id'), 'request_id', 2**32 - 1), 'request_id')
            for key in ('trial_id', 'server_instance_id'):
                require('warmup' not in text(node.get(key), key).lower(), key)
        return cls(mode, kv, cap, prompt, output, node)


@dataclass(frozen=True, slots=True)
class Timing:
    wall_seconds: float
    recomputed_tokens_per_second: float | None
    throughput_eligible: bool

    @classmethod
    def parse(cls, count: int, wall: Json, stored: Json) -> Timing:
        require(count >= 1, 'retained output count')
        seconds = number(wall, 'wall_seconds')
        if count == 1:
            require(seconds == 0 and stored is None, 'singleton timing')
            return cls(seconds, None, False)
        require(seconds > 0, 'multi-output positive wall')
        rate = (count - 1) / seconds
        require(math.isfinite(rate) and math.isclose(number(stored, 'stored rate'), rate,
                                                   rel_tol=1e-9, abs_tol=1e-12), 'rate')
        return cls(seconds, rate, True)


@dataclass(frozen=True, slots=True)
class Observation:
    engine: str
    mode: str
    kv: str
    capacity: int
    prompt_tokens: int
    requested_output_tokens: int
    actual_output_tokens: int
    timing_source_contract: str
    timing: Timing
    commit_groups: int | None
    completion_policy: str
    binding: str
    sources: tuple[Source, ...]
    schema: str = 'accepted-output-observation-v1'
    cross_engine_qualified: bool = False
