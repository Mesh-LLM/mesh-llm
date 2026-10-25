"""Evaluate only archived statistics functions; emit independent CPython fixtures."""
import ast
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import struct
from fractions import Fraction
from types import ModuleType
from typing import TypedDict


class ReductionFixture(TypedDict):
    inputs: list[str]
    fsum: str
    fmean: str
    stdev: str


class RootFixture(TypedDict):
    numerator: str
    denominator: str
    sqrt: str


class UnaryFixture(TypedDict):
    input: str
    output: str


class NumericFixtures(TypedDict):
    reductions: list[ReductionFixture]
    roots: list[RootFixture]
    log: list[UnaryFixture]
    exp: list[UnaryFixture]


def bits(value: float) -> str:
    """Serialize binary64 bits without JSON decimal parser dependencies."""
    return struct.pack(">d", value).hex()


def numeric_fixtures() -> NumericFixtures:
    """Use CPython operations directly, independently of the Rust arithmetic."""
    tiny = float.fromhex("0x0.0000000000001p-1022")
    groups = [
        [1.0, 2.0**-53, 2.0**-107],
        [1.0, 2.0**-53, -2.0**-107],
        [1.0, 2.0**-53],
        [math.nextafter(1.0, math.inf), 2.0**-53],
        [1e100, 1.0, -1e100, 2.0**-52, -2.0**-53],
        [tiny, 2*tiny, -tiny, -2*tiny],
        [tiny, 2*tiny, 4*tiny],
        [-0.0, 0.0],
        [1.0, math.nextafter(1.0, math.inf), math.nextafter(1.0, 0.0)],
        [2.0**900, -2.0**900, 2.0**-900],
    ]
    reductions: list[ReductionFixture] = [ReductionFixture(inputs=list(map(bits, values)), fsum=bits(math.fsum(values)),
                       fmean=bits(statistics.fmean(values)), stdev=bits(statistics.stdev(values)))
                  for values in groups]
    # Exercise exact roots on both sides of even and odd midpoint ties, plus
    # underflow and the normal/subnormal boundary. The oracle is CPython's
    # actual fraction-root routine, not a reimplementation of the Rust search.
    roots: list[RootFixture] = []
    for low in [0.0, tiny, math.nextafter(2.0**-1022, 0.0),
                1.0, math.nextafter(1.0, math.inf), 2.0**900]:
        high = math.nextafter(low, math.inf)
        midpoint = (Fraction(low) + Fraction(high)) / 2
        square = midpoint * midpoint
        delta = Fraction(1, square.denominator * 8)
        for value in [square - delta, square, square + delta]:
            roots.append(RootFixture(numerator=str(value.numerator), denominator=str(value.denominator),
                              sqrt=bits(getattr(statistics, "_float_sqrt_of_frac")(value.numerator, value.denominator))))
    log_inputs = [tiny, 2.0**-1022, 0.5, math.nextafter(1.0, 0.0), 1.0,
                  math.nextafter(1.0, math.inf), 1/.97, 2.0, sys.float_info.max]
    exp_inputs = [-745.0, -708.0, -1.0, -2.0**-53, 0.0, 2.0**-52, 1.0, 709.0]
    return NumericFixtures(reductions=reductions, roots=roots,
                log=[UnaryFixture(input=bits(x), output=bits(math.log(x))) for x in log_inputs],
                exp=[UnaryFixture(input=bits(x), output=bits(math.exp(x))) for x in exp_inputs])


def main() -> None:
    source = Path(__file__).resolve().parents[5] / "crates/mesh-specialize/KNOWLEDGE/evidence/stage3-20261024/runner/stats.py"
    functions = {"t95", "bootstrap_ci", "t_ci", "verdict", "analyze_metric", "analyze"}
    constants = {"METRICS", "T95", "REGRESSION_TOLERANCE", "BOOTSTRAP_RESAMPLES", "BOOTSTRAP_SEED"}
    nodes: list[ast.stmt] = [node for node in ast.parse(source.read_text()).body
             if (isinstance(node, ast.FunctionDef) and node.name in functions)
             or (isinstance(node, ast.Assign) and any(
                 isinstance(target, ast.Name) and target.id in constants for target in node.targets))]
    archived = ModuleType("archived_stats")
    archived.__dict__.update(random=random, statistics=statistics, math=math)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), archived.__dict__)
    rng = random.Random(1393)
    stream = [rng.random() for _ in range(630)]
    rng = random.Random(1393)
    words = [rng.getrandbits(32) for _ in range(1250)]
    samples = []
    for cell in ["mtp0-bf16,in=8192", "mtp0-bf16,in=106"]:
        for pair in range(7):
            for side in ["ours", "ninfer"]:
                metrics = {name: (0.91 + pair * 0.02 + index * 0.001 if side == "ours" else 1.0)
                           for index, name in enumerate(archived.METRICS)}
                samples.append(dict(cell=cell, rep=pair, side=side, metrics=metrics,
                                    status="ok", valid=True, reasons=[]))
    report = archived.analyze(samples, [], set())
    traversal_rng = random.Random(1393)
    sentinels = []
    for cell in sorted({sample["cell"] for sample in samples}):
        pairs = [(next(s for s in samples if s["cell"] == cell and s["rep"] == pair and s["side"] == "ours"),
                  next(s for s in samples if s["cell"] == cell and s["rep"] == pair and s["side"] == "ninfer"))
                 for pair in range(7)]
        for metric in archived.METRICS:
            archived.analyze_metric(metric, pairs, traversal_rng, False)
            probe = random.Random()
            probe.setstate(traversal_rng.getstate())
            sentinels.append(probe.random())
    cases = []
    for ratios in [[.91, 1.02, .99, 1.01, 1., .97, 1.03],
                   [.9999999999999998, 1., 1.0000000000000002, .98, 1.02, .99, 1.01], [.9, 1.1]]:
        cases.append(dict(ratios=ratios, boot=archived.bootstrap_ci(ratios, random.Random(1393)),
                          t=archived.t_ci(ratios)))
    mismatch_ratios = [0.9901750469566662, 0.9877968185159555, 0.9850051693266104,
                       0.9670942878736977, 0.9730355027261726, 0.9655132049839892,
                       0.9909922542136023]
    logs = list(map(math.log, mismatch_ratios))
    mean = math.fsum(logs) / len(logs)
    two_pass = math.sqrt(math.fsum((value - mean) ** 2 for value in logs) / (len(logs) - 1))
    exact = statistics.stdev(logs)
    assert two_pass.hex() == "0x1.72c48f261d765p-7"
    assert exact.hex() == "0x1.72c48f261d764p-7"
    cases.append(dict(ratios=mismatch_ratios,
                      boot=archived.bootstrap_ci(mismatch_ratios, random.Random(1393)),
                      t=archived.t_ci(mismatch_ratios)))
    # Nonconstant intervals adjacent to the registered reciprocal threshold.
    base = [.96, .97, .98, .99, 1.0, 1.01, 1.02]
    scale = (1/.97) / archived.t_ci(base)[1]
    for factor in [math.nextafter(scale, 0.0), scale, math.nextafter(scale, math.inf)]:
        ratios = [value * factor for value in base]
        cases.append(dict(ratios=ratios, boot=archived.bootstrap_ci(ratios, random.Random(1393)),
                          t=archived.t_ci(ratios)))
    numeric = numeric_fixtures()
    for case in cases:
        values = list(map(math.log, case["ratios"]))
        numeric["reductions"].append(ReductionFixture(inputs=list(map(bits, values)),
            fsum=bits(math.fsum(values)), fmean=bits(statistics.fmean(values)),
            stdev=bits(statistics.stdev(values))))
    print(json.dumps(dict(python=sys.version, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         numeric=numeric,
                         random=[stream[i] for i in [0, 1, 310, 311, 312, 623, 624, 629]],
                         words=[words[i] for i in [0, 1, 622, 623, 624, 1247, 1248, 1249]],
                         cases=cases, traversal=report, traversal_next_random=sentinels,
                         thresholds=[dict(high=h, verdict=archived.verdict("lower", 1., .99, h))
                                     for h in [math.nextafter(1 / .97, 0), 1 / .97,
                                               math.nextafter(1 / .97, math.inf)]]), indent=2))


if __name__ == "__main__":
    main()
