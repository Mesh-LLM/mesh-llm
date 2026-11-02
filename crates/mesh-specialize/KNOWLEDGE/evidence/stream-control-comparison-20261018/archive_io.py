# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# How to run: imported by verify.py and test_tamper.py, stdlib only.
from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final, TypeAlias

JSON: TypeAlias = 'None | bool | int | float | str | list[JSON] | dict[str, JSON]'
OMITTED_SHA: Final = 'df8036a78a20ef816303b21f690c47ef3bba92bfc31506896541e6a69b1844c3'


@dataclass(frozen=True, slots=True)
class Refused(Exception):
    reason: str

    def __str__(self) -> str:
        return self.reason


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise Refused(reason)


def pairs(items: list[tuple[str, JSON]]) -> dict[str, JSON]:
    result: dict[str, JSON] = {}
    for key, value in items:
        require(key not in result, 'duplicate JSON key')
        result[key] = value
    return result


def parse(data: bytes) -> JSON:
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda value: require(False, 'nonfinite JSON: ' + value))


def mapping(value: JSON) -> dict[str, JSON]:
    if not isinstance(value, dict):
        raise Refused('expected mapping')
    return value


def sequence(value: JSON) -> list[JSON]:
    if not isinstance(value, list):
        raise Refused('expected sequence')
    return value


def text(value: JSON) -> str:
    if not isinstance(value, str):
        raise Refused('expected string')
    return value


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe(value: JSON) -> str:
    name = text(value)
    path = PurePosixPath(name)
    require(bool(name) and not path.is_absolute() and '..' not in path.parts
            and '.' not in path.parts and str(path) == name and '\\' not in name,
            'unsafe member path')
    return name


def sha(value: JSON) -> str:
    value = text(value)
    require(re.fullmatch('[0-9a-f]{64}', value) is not None, 'invalid sha256')
    return value


@dataclass(frozen=True, slots=True)
class Archive:
    root: Path
    inventory: tuple[dict[str, JSON], ...]

    def rows(self, namespace: str) -> tuple[dict[str, JSON], ...]:
        return tuple(row for row in self.inventory if row['namespace'] == namespace)

    def row(self, namespace: str, suffix: str) -> dict[str, JSON]:
        rows = [row for row in self.rows(namespace) if text(row['path']).endswith('/' + suffix)]
        if namespace == 'local':
            rows = [row for row in rows if text(row['path']).split(
                '/qwen-gpu-execution-1224198be9024f468798664e62594f99/', 1)[1] == suffix]
        require(len(rows) == 1, 'missing or ambiguous receipt: ' + suffix)
        return rows[0]

    def raw(self, namespace: str, suffix: str) -> bytes:
        row = self.row(namespace, suffix)
        require(row['sha256'] != OMITTED_SHA, 'payload unavailable: privacy omission')
        return gzip.decompress((self.root / safe(row['retained'])).read_bytes())

    def doc(self, namespace: str, suffix: str) -> dict[str, JSON]:
        return mapping(parse(self.raw(namespace, suffix)))
