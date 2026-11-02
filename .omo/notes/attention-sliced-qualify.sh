#!/usr/bin/env bash
# Queue quality, safety, and timing separately; each owns the GPU lock until exit.
set -euo pipefail
[[ $# == 4 ]] || {
    printf 'usage: bash %s ROOT BUNDLE NEW_OUT quality|safety|timing\n' "$0" >&2
    exit 2
}
ROOT=$(realpath -e "${1:?workspace root}")
BUNDLE=$(realpath -e "${2:?bundle}")
OUT=${3:?new evidence directory}
MODE=${4:?quality, safety, or timing}
case "$MODE" in quality|safety|timing) ;; *) exit 2 ;; esac
[[ $OUT == /* ]] || OUT="$PWD/$OUT"
NINFER=/data/parity4-evidence-20261025/pinned-reference-quality/ppl-fp8-c512-s256/report.json
STREAMS=/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice-streams.json
RECEIPT=/data/parity4-evidence-20261025/final-parity-5e82392666/parity-run/receipts/bf16-off-2048/pair0-ours/measured.json
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
test -x "$BUNDLE/xtask"
test -s "$BUNDLE/probes.ptx"
test -s "$MODEL"
REV=$(< "$BUNDLE/SOURCE_REVISION")
[[ $REV =~ ^[0-9a-f]{40}$ ]]
test -d "$ROOT"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -x 9
[[ ! -e $OUT && ! -L $OUT ]] || {
    printf 'refusing existing evidence output: %s\n' "$OUT" >&2
    exit 1
}
mkdir "$OUT"
docker inspect --format '{{.State.Running}}' comfyui-mcp > "$OUT/comfyui-state.txt"
[[ $(< "$OUT/comfyui-state.txt") == false ]]
(cd "$BUNDLE"; sha256sum -c SHA256SUMS) > "$OUT/bundle-checksums.log"
sha256sum "$0" "$BUNDLE/SHA256SUMS" "$MODEL" > "$OUT/inputs.sha256"
printf 'mode=%s\nroot=%s\nbundle=%s\nrevision=%s\n' \
    "$MODE" "$ROOT" "$BUNDLE" "$REV" > "$OUT/invocation.txt"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=off MESH_SPECIALIZE_SPECULATION_STOP=none
export MESH_SPECIALIZE_FP8_PREFILL_SLICED=on
export MESH_SPECIALIZE_PREFILL_FUSED_QUANT=on
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda" XDG_CACHE_HOME="$OUT/cache"
export PYTHONDONTWRITEBYTECODE=1
mkdir "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"

run_arm() {
    local label=$1 setting=$2 key
    shift 2
    export MESH_SPECIALIZE_ATTENTION_PREFILL_SLICED=$setting
    {
        printf 'CUDA_VISIBLE_DEVICES=%s\n' "$CUDA_VISIBLE_DEVICES"
        for key in ${!MESH_SPECIALIZE_@}; do
            printf '%s=%s\n' "$key" "${!key}"
        done
    } | LC_ALL=C sort > "$OUT/$label.env"
    printf '%q ' "$@" > "$OUT/$label.command"
    printf '\n' >> "$OUT/$label.command"
    sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$BUNDLE/SOURCE_REVISION" \
        "$OUT/inputs.sha256" "$OUT/$label.env" "$OUT/$label.command" \
        > "$OUT/$label.inputs.sha256"
    local rc=0
    "$@" > "$OUT/$label.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$OUT/$label.exit-code"
    return "$rc"
}

if [[ $MODE == quality ]]; then
    test -s "$NINFER"
    test -s "$STREAMS"
    sha256sum "$NINFER" "$STREAMS" "$BUNDLE/compare_scores.py" >> "$OUT/inputs.sha256"
    export MESH_SPECIALIZE_SCORE_MODE=decode MESH_SPECIALIZE_SCORE_LOGITS_HASH=on
    for rows in 9 10 11; do
        export MESH_SPECIALIZE_SCORE_FORWARD_ROWS=$rows
        for arm in off on repeat; do
            setting=on
            [[ $arm != off ]] || setting=off
            run_arm "r$rows-$arm" "$setting" timeout --kill-after=15s 7200 \
                "$BUNDLE/xtask" specialize qwen-model-score \
                --artifact "$MODEL" --streams "$STREAMS" --context 512 --stride 256 \
                --ptx "$BUNDLE/probes.ptx" --device 0 --output "$OUT/r$rows-$arm"
        done
        python3 "$BUNDLE/compare_scores.py" --control "$OUT/r$rows-off" \
            --candidate "$OUT/r$rows-on" --repeat "$OUT/r$rows-repeat" \
            --ninfer "$NINFER" --output "$OUT/r$rows-comparison.json" \
            > "$OUT/r$rows-comparison.log" 2>&1
        jq -e '.verdict == "PASS" and .score_record_repeatable == true and
            (.overall.nll_relative_increase | type == "number" and . <= 0.001)' \
            "$OUT/r$rows-comparison.json" > /dev/null
        printf 'ATTENTION_QUALITY_PASS rows=%s\n' "$rows"
    done
else
    test -s "$RECEIPT"
    sha256sum "$RECEIPT" >> "$OUT/inputs.sha256"
    for rows in 8 9 10 11 12; do
        jq -er --argjson n "$rows" '
            .prompt_token_ids[:$n] |
            if length == $n and all(.[]; type == "number" and . >= 0 and floor == .)
            then map(tostring)|join(",") else error("invalid prompt tokens") end
        ' "$RECEIPT" > "$OUT/p$rows.txt"
        sha256sum "$OUT/p$rows.txt" >> "$OUT/inputs.sha256"
    done
    export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
    if [[ $MODE == safety ]]; then
        KERNEL=fp8_a16_sliced_t16_w4s1
        for fused in off on; do
            export MESH_SPECIALIZE_PREFILL_FUSED_QUANT=$fused
            for rows in 9 10 11 8 12; do
                checks=(memcheck synccheck racecheck)
                # Boundary rows are route smoke controls, not a sanitizer matrix.
                if [[ $rows == 8 || $rows == 12 ]]; then checks=(memcheck); fi
                for check in "${checks[@]}"; do
                    for arm in off on; do
                        label="fused-$fused-r$rows-$check-$arm"
                        run_arm "$label" "$arm" timeout --kill-after=30s 7200 \
                            /opt/cuda/bin/compute-sanitizer --tool "$check" \
                            --kernel-name "kns=$KERNEL" --error-exitcode 3 \
                            --dump-kernel-launches --print-limit 0 --show-backtrace no \
                            --log-file "$OUT/$label.sanitizer.log" \
                            "$BUNDLE/xtask" specialize qwen-model-bench \
                            --artifact "$MODEL" --tokens "@$OUT/p$rows.txt" \
                            --output-tokens 4 --repetitions 1 --ptx "$BUNDLE/probes.ptx" \
                            --device 0 --output "$OUT/$label.json" --capacity 40960
                    done
                    python3 - "$OUT" "$fused" "$rows" "$check" "$KERNEL" <<'PY'
import json
import pathlib
import re
import sys

out, fused, rows, tool, kernel = sys.argv[1:]
out = pathlib.Path(out)
counts = {}
launches = {}
for arm in ("off", "on"):
    label = f"fused-{fused}-r{rows}-{tool}-{arm}"
    if (out / f"{label}.exit-code").read_text().strip() != "0":
        raise SystemExit(f"nonzero tool exit: {label}")
    text = (out / f"{label}.sanitizer.log").read_text()
    active = False
    count = total = 0
    for line in text.splitlines():
        if line.startswith("========= Launch #"):
            total += 1
            active = "filtered" not in line
        match = re.match(r"^=========   Kernel:\s+(\S+)", line)
        if active and match and match[1] == kernel:
            count += 1
    if total == 0:
        raise SystemExit(f"missing launch dump: {label}")
    summary = (
        r"RACECHECK SUMMARY:\s+0 hazards\b"
        if tool == "racecheck" else r"ERROR SUMMARY:\s+0 errors\b"
    )
    if not re.search(summary, text):
        raise SystemExit(f"missing clean {tool} summary: {label}")
    if arm == "on" and int(rows) in (9, 10, 11) and count == 0:
        raise SystemExit(f"no instrumented target launches: {label}")
    counts[arm] = count
    launches[arm] = total
result = {
    "rows": int(rows), "fused_quant": fused, "tool": tool,
    "instrumented_target_launches": counts, "total_launches": launches,
    "scope": "target-kernel route smoke" if int(rows) in (8, 12)
             else ("target-kernel sanitizer and route difference" if fused == "on"
                   else "target-kernel sanitizer and route equality"),
}
(out / f"fused-{fused}-r{rows}-{tool}-routes.json").write_text(
    json.dumps(result, indent=2) + "\n"
)
if int(rows) in (8, 12):
    if counts["off"] != counts["on"]:
        raise SystemExit("boundary-control target route counts differ")
elif fused == "off":
    # Without fused quantization, generic dispatch already selects sliced attention.
    if counts["off"] != counts["on"]:
        raise SystemExit("fused-off target route counts differ")
elif counts["on"] <= counts["off"]:
    raise SystemExit("no additional instrumented sliced launches in attention arm")
PY
                    printf 'ATTENTION_SAFETY_PASS fused=%s rows=%s tool=%s\n' \
                        "$fused" "$rows" "$check"
                done
            done
        done
    else
        for kv in bf16 fp8; do
            export MESH_SPECIALIZE_KV_DTYPE=$kv
            for rows in 9 10 11 8 12; do
                for pair in 0 1 2; do
                    order=(off on)
                    if (( pair % 2 )); then order=(on off); fi
                    for arm in "${order[@]}"; do
                        label="$kv-r$rows-p$pair-$arm"
                        run_arm "$label" "$arm" timeout --kill-after=15s 900 \
                            "$BUNDLE/xtask" specialize qwen-model-bench \
                            --artifact "$MODEL" --tokens "@$OUT/p$rows.txt" \
                            --output-tokens 32 --repetitions 3 --ptx "$BUNDLE/probes.ptx" \
                            --device 0 --output "$OUT/$label.json" --capacity 40960
                    done
                    python3 - "$OUT" "$kv" "$rows" "$pair" <<'PY'
import json
import math
import pathlib
import sys

out, kv, rows, pair = sys.argv[1:]
out = pathlib.Path(out)
rows, pair = int(rows), int(pair)
prompt = [int(x) for x in (out / f"p{rows}.txt").read_text().strip().split(",")]
if len(prompt) != rows:
    raise SystemExit("prompt file count mismatch")
reports = {}
for arm in ("off", "on"):
    path = out / f"{kv}-r{rows}-p{pair}-{arm}.json"
    report = json.loads(path.read_text())
    if (report.get("completed") is not True
            or report.get("prompt_token_ids") != prompt
            or report.get("prompt_tokens") != rows
            or report.get("fixed_output_tokens") != 32
            or report.get("repetition_count") != 3):
        raise SystemExit(f"benchmark protocol mismatch: {path}")
    reps = report.get("repetitions")
    if not isinstance(reps, list) or len(reps) != 3:
        raise SystemExit(f"expected three repetitions: {path}")
    for index, rep in enumerate(reps, start=1):
        if rep.get("repetition") != index or rep.get("input_token_ids") != prompt:
            raise SystemExit(f"repetition/prompt mismatch: {path} repetition {index}")
        for field in ("prefill_seconds", "decode_total_seconds",
                      "native_request_wall_seconds"):
            value = rep.get(field)
            if (type(value) not in (int, float)
                    or not math.isfinite(value) or value <= 0):
                raise SystemExit(f"invalid {field}: {path} repetition {index}")
        ids = rep.get("generated_token_ids")
        if (not isinstance(ids, list) or len(ids) != 32
                or any(type(x) is not int or not 0 <= x <= 0xffffffff for x in ids)):
            raise SystemExit(f"invalid generated IDs: {path} repetition {index}")
    reports[arm] = reps
comparisons = []
for index, (off, on) in enumerate(zip(reports["off"], reports["on"]), start=1):
    identical = off["generated_token_ids"] == on["generated_token_ids"]
    if rows in (8, 12) and not identical:
        raise SystemExit(f"unchanged-control generated IDs differ: repetition {index}")
    ratio = on["prefill_seconds"] / off["prefill_seconds"]
    if not math.isfinite(ratio) or ratio <= 0:
        raise SystemExit(f"invalid prefill ratio: repetition {index}")
    comparisons.append({
        "repetition": index,
        "off_prefill_seconds": off["prefill_seconds"],
        "on_prefill_seconds": on["prefill_seconds"],
        "prefill_ratio": ratio,
        "token_ids_identical": identical,
    })
result = {
    "kv": kv, "rows": rows, "pair": pair,
    "order": ["on", "off"] if pair % 2 else ["off", "on"],
    "identity_gated": rows in (8, 12),
    "quality_gate": "independent quality mode; timing is not an NLL verdict",
    "repetitions": comparisons,
}
(out / f"{kv}-r{rows}-p{pair}-comparison.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
PY
                    printf 'ATTENTION_TIMING_PAIR_DONE kv=%s rows=%s pair=%s\n' \
                        "$kv" "$rows" "$pair"
                done
            done
        done
    fi
fi
(cd "$BUNDLE"; sha256sum -c SHA256SUMS) > "$OUT/bundle-checksums-after.log"
# Inventory only bounded evidence, including score records, never mutable caches.
python3 - "$OUT" "$MODE" <<'PY'
import hashlib
import pathlib
import sys

out, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
files = [p for p in out.iterdir() if p.is_file() and p.name != "evidence.sha256"]
if mode == "quality":
    for rows in (9, 10, 11):
        for arm in ("off", "on", "repeat"):
            score = out / f"r{rows}-{arm}"
            manifest = score / "manifest.json"
            if not manifest.is_file() or manifest.stat().st_size == 0:
                raise SystemExit(f"missing score manifest: {manifest}")
            files.extend(p for p in score.rglob("*") if p.is_file())
with (out / "evidence.sha256").open("x") as inventory:
    for path in sorted(files):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        inventory.write(f"{digest.hexdigest()}  {path.relative_to(out)}\n")
PY
printf 'ATTENTION_QUALIFICATION_DONE mode=%s\n' "$MODE"
