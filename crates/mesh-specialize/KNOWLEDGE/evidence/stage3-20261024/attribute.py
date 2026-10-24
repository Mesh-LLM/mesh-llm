import json
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

FAMILIES = [
    ("gdn", r"gdn|delta|recurren|conv|ssm|^prepare_kernel$|^mma_kernel$"),
    ("attention", r"attention|attn|softmax|flash|mxfp8_tiled|mxfp8_kv|kv_tiled|causal_tiled|causal_natural|grouped_mma|"
                   r"kv_cache|kv_append|kv_fp8|write_fp8|paged"),
    ("nvfp4 gemm", r"nvfp4|fp4|_a4_"),
    ("fp8 gemm", r"fp8|e4m3|_a8_|mxf8|gemm|linear|matmul|cutlass"),
    ("norm/rope/elementwise", r"norm|rope|rotary|residual|add|mul|scale|silu|sigmoid|gate|cast|copy|fill|embed|greedy|argmax"),
]


CHUNKS = {"pg19-8k": 4, "wiki-32k": 16}


def family(name: str) -> str:
    lowered = name.lower()
    for label, pattern in FAMILIES:
        if re.search(pattern, lowered):
            return label
    return "other"


def ours(path: Path) -> dict[str, float]:
    groups = json.loads(path.read_text())["stream_prefill_profile"]["kernels"]["groups"]
    out = defaultdict(float)
    for g in groups:
        out[family(g["kernel"])] += g["total_gpu_ms"]
    return dict(out)


def ninfer(rep: Path, chunks: int) -> dict[str, float]:
    sqlite_path = rep.with_suffix(".sqlite")
    if not sqlite_path.exists():
        subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true", "--output", str(sqlite_path),
                        str(rep)], check=True, capture_output=True)
    db = sqlite3.connect(sqlite_path)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    ranges = db.execute(
        "SELECT start, end, COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)) FROM NVTX_EVENTS "
        "WHERE eventType = 59 OR eventType = 60").fetchall()
    windows = [(s, e) for s, e, t in ranges if t == "prefill" and e]
    if windows:
        timed = sorted(windows)[-chunks:]
    else:
        # NInfer dev (2c94555b+): one "generate" range per request, per-layer "prefill.*" ranges inside it.
        # The timed request is the last generate; its window spans its first to last prefill.* range.
        gen = sorted((s, e) for s, e, t in ranges if t == "generate" and e)
        gs, ge = gen[-1]
        inner = [(s, e) for s, e, t in ranges if t and t.startswith("prefill.") and e and gs <= s <= ge]
        timed = [(min(s for s, _ in inner), max(e for _, e in inner))]
    out = defaultdict(float)
    rows = db.execute(
        "SELECT k.start, k.end, k.shortName, r.start FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = k.correlationId")
    for start, end, name_id, launched in rows:
        if any(ws <= launched <= we for ws, we in timed):
            out[family(names.get(name_id, "?"))] += (end - start) / 1e6
    return dict(out)


def main() -> None:
    root = Path(sys.argv[1])
    print("| KV | Prompt | Family | Ours ms | NInfer ms | Ours - NInfer |")
    print("|---|---|---|---|---|---|")
    for kv in ("fp8", "bf16"):
        for prompt in ("pg19-8k", "wiki-32k"):
            o_path, n_path = root / f"ours-{kv}-{prompt}.json", root / f"ninfer-{kv}-{prompt}.nsys-rep"
            if not (o_path.exists() and n_path.exists()):
                print(f"| {kv} | {prompt} | missing | - | - | - |")
                continue
            o, n = ours(o_path), ninfer(n_path, CHUNKS[prompt])
            for fam in [f for f, _ in FAMILIES] + ["other", "total"]:
                a = sum(o.values()) if fam == "total" else o.get(fam, 0.0)
                b = sum(n.values()) if fam == "total" else n.get(fam, 0.0)
                print(f"| {kv} | {prompt} | {fam} | {a:.1f} | {b:.1f} | {a - b:+.1f} |")


main()
