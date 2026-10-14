"""Typed contracts for the stdlib matched-report semantic gate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

Json: TypeAlias = None | bool | int | float | str | list['Json'] | dict[str, 'Json']
Verdict: TypeAlias = Literal['PASS', 'FAIL', 'parity']
METRICS: Final = ('target_prefill_ms', 'ttft_ms', 'decode_tok_s', 'full_request_ms')


@dataclass(frozen=True, slots=True)
class EvidenceError(Exception):
    location: str
    detail: str

    def __str__(self) -> str:
        return f'{self.location}: {self.detail}'


@dataclass(frozen=True, slots=True)
class Sample:
    cell: str
    side: str
    rep: int
    kv: str
    mode: str
    input_tokens: int
    status: str
    valid: bool
    reasons: tuple[str, ...]
    metrics: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class Metric:
    name: str
    direction: str
    gating: bool
    n: int
    ours_median: float
    ninfer_median: float
    ratio: float
    boot_ci: tuple[float, float]
    t_ci: tuple[float, float]
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class Cell:
    name: str
    pairs: int
    excluded: tuple[str, ...]
    metrics: tuple[Metric, ...]
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class MetricResult:
    metric: str
    verdict: Verdict
    improvement_supported: bool


@dataclass(frozen=True, slots=True)
class CellResult:
    cell: str
    verdict: Verdict
    complete: bool
    reasons: tuple[str, ...]
    metrics: tuple[MetricResult, ...]


@dataclass(frozen=True, slots=True)
class GateResult:
    schema: str
    verdict: Verdict
    complete: bool
    required_pairs: int
    expected_cells: tuple[str, ...]
    reasons: tuple[str, ...]
    cells: tuple[CellResult, ...]
    capacity_verification: str = 'NOT VERIFIED'
    provenance_verification: str = 'NOT VERIFIED'
