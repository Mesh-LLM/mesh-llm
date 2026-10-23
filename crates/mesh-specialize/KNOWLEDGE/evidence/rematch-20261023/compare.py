import re
import sys
from pathlib import Path

METRICS = ("target_prefill_ms", "ttft_ms", "decode_tok_s", "mtp_round_ms", "full_request_ms")
ROW = re.compile(r"\| (\S+,in=\d+) \| (\w+)(?: \(info\))? \| \d+ \| (\S+) \| (\S+) \| (\S+) \| (\[[^]]*\]|\S+) \| (?:\[[^]]*\]|\S+) \| (\S+) \|")


def load(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    for line in path.read_text().splitlines():
        m = ROW.match(line)
        if m and m.group(2) in METRICS:
            rows[(m.group(1), m.group(2))] = {"ours": m.group(3), "ninfer": m.group(4), "ratio": m.group(5),
                                             "ci": m.group(6), "verdict": m.group(7)}
    return rows


def order(cell: str) -> tuple[int, int]:
    configs = ["mtp0-bf16", "mtp4-bf16", "mtp4-fp8", "fastest"]
    name, tokens = cell.split(",in=")
    return configs.index(name) if name in configs else 99, int(tokens)


def main() -> None:
    old, new = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    print("| Cell | Metric | Oct 21 ours/NInfer | Today ours/NInfer | Today 95% CI | Today ours | Today NInfer | Verdict |")
    print("|---|---|---|---|---|---|---|---|")
    for cell in sorted({c for c, _ in new}, key=order):
        for metric in METRICS:
            row = new.get((cell, metric))
            if not row or row["ratio"] == "null":
                continue
            before = old.get((cell, metric), {}).get("ratio", "-")
            print(f"| {cell} | {metric} | {before} | {row['ratio']} | {row['ci']} | {row['ours']} | {row['ninfer']} | "
                  f"{row['verdict']} |")


main()
