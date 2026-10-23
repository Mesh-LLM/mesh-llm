import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rematch-20261023"))
SOURCE = (Path(__file__).resolve().parent.parent / "rematch-20261023" / "attribute.py").read_text()
NS: dict = {}
exec(compile(SOURCE.replace("\nmain()\n", "\n"), "attribute", "exec"), NS)
family, ninfer, chunks = NS["family"], NS["ninfer"], NS["CHUNKS"]


def ours(path: Path) -> dict[str, float]:
    groups = json.loads(path.read_text())["stream_prefill_profile"]["kernels"]["groups"]
    out = defaultdict(float)
    for g in groups:
        out[family(g["kernel"])] += g["total_gpu_ms"]
    return dict(out)


def main() -> None:
    before, after, nsys = (Path(a) for a in sys.argv[1:4])
    print("| KV | Prompt | Family | Before (fastest) ms | After (all flags) ms | NInfer ms | Before - NInfer | After - NInfer |")
    print("|---|---|---|---|---|---|---|---|")
    for kv in ("fp8", "bf16"):
        for prompt in ("pg19-8k", "wiki-32k"):
            b = ours(before / f"ours-{kv}-{prompt}.json")
            a = ours(after / f"profile-all-{kv}-{prompt}.json")
            n = ninfer(nsys / f"ninfer-{kv}-{prompt}.nsys-rep", chunks[prompt])
            families = sorted(set(b) | set(a) | set(n)) + ["total"]
            for fam in families:
                pick = (lambda d: sum(d.values())) if fam == "total" else (lambda d, f=fam: d.get(f, 0.0))
                vb, va, vn = pick(b), pick(a), pick(n)
                print(f"| {kv} | {prompt} | {fam} | {vb:.1f} | {va:.1f} | {vn:.1f} | {vb - vn:+.1f} | {va - vn:+.1f} |")


main()
