#!/usr/bin/env bash
# Parent-only GPU profile. Helpers must NOT execute this script.
# Nsight Compute --set full on the prefill (prompt) attention kernels of ours and NInfer, 8K
# pg19 prompt, BF16 and FP8 KV. Answers the open questions in .omo/notes/prefill-attn.md:
# where the +6.5 us/CTA fixed cost goes (prologue Q load / Q divide / partial stores) and
# what stalls the +4.4% per-tile loop cost. Optional third arm profiles the candidate entry
# (MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=on) once its bundle exists.
#
# Run on Carrack under a memory cap (refuses to run without one):
#   systemd-run --user --unit=parity-pattn-ncu --working-directory=$RT -p MemoryMax=48G \
#     -p MemorySwapMax=8G /usr/bin/bash -c "EVIDENCE_ROOT=/data/parity4-evidence-20261025/prefill-attn-ncu-20261031 \
#       bash $RT/inputs/prefill-attn-ncu.sh > $RT/tmp/prefill-attn-ncu.out 2>&1"
# Optional: CANDIDATE_BUNDLE=$RT/helper-pattn-gates adds ours-fp8-vio.
#
# Launch selection: each engine runs one warmup request (full 8K prefill) and one measured
# request, so every prompt-attention entry is launched 2 x 64 = 128 times (16 attention layers
# x 4 chunks of 2048; nsys 2026-10-29 counts, prefill-attn.md). Skipping the warmup and
# profiling the next 64 launches per entry covers the full measured prefill (all four
# chunks: FP8 grids (16,24,4) x16 + (16,24,7) x48; BF16 (32,24,1) x64). The checker fails
# closed on any other name, count or grid.
# Prefill attention is eager (no graph position variant), so kernel replay is valid.
set -euo pipefail
OUT=${EVIDENCE_ROOT:?Set EVIDENCE_ROOT to a new absolute evidence directory}
[[ $OUT == /* ]] || { echo "EVIDENCE_ROOT must be absolute" >&2; exit 2; }
if [[ ${1-} != --under-deadline ]]; then
    exec timeout --signal=TERM --kill-after=30s 5400s bash "$0" --under-deadline
fi
cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
mem_max=$(cat "$cg/memory.max" 2>/dev/null || echo max)
[[ $mem_max != max ]] || { echo "refusing to run without a cgroup MemoryMax (see header)" >&2; exit 2; }
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9 # blocking: wait for queued GPU work, never skip

RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE=${RUNTIME_BUNDLE:-$RT/final-bundle-42800f6278}
CANDIDATE_BUNDLE=${CANDIDATE_BUNDLE:-}
ADAPTER=$RT/final-ninfer-adapter/ninfer_parity_adapter
NINFER_LIB=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/lib
ART=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
TOKENS=$RT/inputs/pg19-8k.txt
NTOKENS=/data/parity4-evidence-20261025/ninfer-mtp4-8192-frozen-prompt/tokens8192.u32
NCU=${NCU:-/opt/cuda-12.8/bin/ncu}
[[ -x $NCU && -x $BUNDLE/xtask && -r $BUNDLE/probes.ptx && -x $ADAPTER && -r $ART ]]
[[ -r $TOKENS && -r $NTOKENS ]]
for command in jq python3 sha256sum; do command -v "$command" >/dev/null; done
SCRIPT=$(readlink -f "${BASH_SOURCE[0]}")
mkdir "$OUT" # never overwrite earlier evidence
trap 'printf "%s\n" "$?" > "$OUT/exit-code.txt"' EXIT
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
echo "memory.max=$mem_max cgroup=$cg" > "$OUT/memory-limit.txt"
(cd "$BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/bundle-check.txt"
(cd "$RT/final-ninfer-adapter" && sha256sum -c SHA256SUMS) > "$OUT/adapter-check.txt"
if [[ -n $CANDIDATE_BUNDLE ]]; then
    (cd "$CANDIDATE_BUNDLE" && sha256sum -c SHA256SUMS) > "$OUT/candidate-check.txt"
    cp "$CANDIDATE_BUNDLE/SOURCE_REVISION" "$OUT/CANDIDATE_SOURCE_REVISION"
fi
cp "$BUNDLE/SOURCE_REVISION" "$OUT/"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ADAPTER" "$TOKENS" "$NTOKENS" "$SCRIPT" \
    > "$OUT/inputs.sha256"
"$NCU" --version > "$OUT/ncu-version.txt"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 > "$OUT/device-before.txt"

# --launch-skip/--launch-count count launches matching the filter. Arms with two entries
# (producer + merge, alternating per layer) skip 128 and count 128; single-entry arms 64/64.
SKIP_CASES=${SKIP_CASES:-}
profile() { # name filter skip count cmd...
    local name=$1 filter=$2 skip=$3 count=$4; shift 4
    if [[ " $SKIP_CASES " == *" $name "* ]]; then echo "PATTN_NCU_SKIP $name"; return 0; fi
    local cmd=("$NCU" --config-file 0 --target-processes all --devices 0
        --kernel-name-base function --kernel-name "$filter"
        --launch-skip "$skip" --launch-count "$count" --replay-mode kernel
        --set full --import-source no --check-exit-code yes
        --export "$OUT/$name" "$@")
    printf '%q ' "${cmd[@]}" > "$OUT/$name.command.txt"; printf '\n' >> "$OUT/$name.command.txt"
    echo "PATTN_NCU_START $name $(date -Is)"
    # Counters need admin (RmProfilingAdminOnly=1), as for the 10-29 verify ncu runs.
    sudo -n --preserve-env env LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" "${cmd[@]}" > "$OUT/$name.log" 2>&1
    sudo -n chown -R "$(id -u):$(id -g)" "$OUT"
    [[ -s $OUT/$name.ncu-rep ]]
    "$NCU" --config-file 0 --import "$OUT/$name.ncu-rep" --page raw --csv --print-units base \
        --print-kernel-base function --log-file "$OUT/$name-raw.csv" > /dev/null 2>&1
    "$NCU" --config-file 0 --import "$OUT/$name.ncu-rep" --page details --csv \
        --log-file "$OUT/$name-details.csv" > /dev/null 2>&1
    "$NCU" --config-file 0 --import "$OUT/$name.ncu-rep" --page source --csv --print-source sass \
        --log-file "$OUT/$name-sass.csv" > /dev/null 2>&1 || true
    echo "PATTN_NCU_DONE $name $(date -Is)"
}
ours() { # kv name filter skip count [extra env...]
    local kv=$1 name=$2 filter=$3 skip=$4 count=$5; shift 5
    (export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
    export MESH_SPECIALIZE_KV_DTYPE=$kv MESH_SPECIALIZE_SPECULATION=mtp4
    export MESH_SPECIALIZE_SPECULATION_STOP=none MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
    export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
    export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
    for assignment in "$@"; do export "${assignment?}"; done
    local b=${PROFILE_BUNDLE:-$BUNDLE}
    profile "$name" "$filter" "$skip" "$count" "$b/xtask" specialize qwen-model-bench --artifact "$ART" \
        --tokens "@$TOKENS" --output-tokens 16 --repetitions 1 --ptx "$b/probes.ptx" \
        --device 0 --output "$OUT/$name.json" --capacity 40960)
}
ninfer() { # kv name filter skip count
    local kv=$1 name=$2 filter=$3 skip=$4 count=$5
    (export LD_LIBRARY_PATH=$NINFER_LIB:/opt/cuda/targets/x86_64-linux/lib
    profile "$name" "$filter" "$skip" "$count" "$ADAPTER" --artifact "$ART" --tokens "$NTOKENS" --device 0 \
        --max-context 40960 --prefill-chunk 2048 --kv "$kv" --speculation 4 \
        --proposal-head optimized --output-tokens 16 --warmup-output-tokens 6 --temperature 0 \
        --seed 1 --allow-prefix-reuse false --stop none --warmup 1 --repetitions 1 \
        --output "$OUT/$name.json")
}
OURS_FP8='regex:^attention_prompt_fp8_mma_v3_(k_rotated|merge)$'
OURS_VIO='regex:^attention_prompt_fp8_mma_v3_(k_rotated_vio|merge)$'
NF_FP8='regex:^(mxfp8_kv_tiled_mma_kernel|causal_tiled_merge_kernel)$'
ours fp8 ours-fp8 "$OURS_FP8" 128 128
ninfer fp8 ninfer-fp8 "$NF_FP8" 128 128
ours bf16 ours-bf16 'regex:^attention_prompt_bf16_tiled$' 64 64
ninfer bf16 ninfer-bf16 'regex:^bf16_kv_tiled_mma_kernel$' 64 64
if [[ -n $CANDIDATE_BUNDLE ]]; then
    PROFILE_BUNDLE=$CANDIDATE_BUNDLE ours fp8 ours-fp8-vio "$OURS_VIO" 128 128 \
        MESH_SPECIALIZE_PREFILL_ATTN_VECTOR_IO=on
fi
nvidia-smi -i 0 > "$OUT/device-after.txt"

# A profiler exit 0 with zero or wrong matches is not a pass: check names, counts, grids.
python3 - "$OUT" "${CANDIDATE_BUNDLE:+vio}" <<'PY'
import csv, sys
from collections import Counter, defaultdict
out, vio = sys.argv[1], sys.argv[2] == "vio"
arms = {
    "ours-fp8": {"attention_prompt_fp8_mma_v3_k_rotated": 64, "attention_prompt_fp8_mma_v3_merge": 64},
    "ninfer-fp8": {"mxfp8_kv_tiled_mma_kernel": 64, "causal_tiled_merge_kernel": 64},
    "ours-bf16": {"attention_prompt_bf16_tiled": 64},
    "ninfer-bf16": {"bf16_kv_tiled_mma_kernel": 64},
}
if vio:
    arms["ours-fp8-vio"] = {"attention_prompt_fp8_mma_v3_k_rotated_vio": 64,
                            "attention_prompt_fp8_mma_v3_merge": 64}
grids = {"ours-fp8": {"16,24,4": 16, "16,24,7": 48}, "ninfer-fp8": {"16,24,4": 16, "16,24,7": 48},
         "ours-bf16": {"32,24,1": 64}, "ninfer-bf16": {"32,24,1": 64}}
need = ["gpu__time_duration.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed",
        "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"]
summary = {}
for arm, expected in arms.items():
    launches, grid, durations = defaultdict(set), defaultdict(Counter), defaultdict(float)
    with open(f"{out}/{arm}-raw.csv", newline="") as f:
        rows = list(csv.reader(f))
    header, units, data = rows[0], rows[1], rows[2:]
    col = {name: i for i, name in enumerate(header)}
    for r in data:
        name = r[col["Kernel Name"]].split("(")[0].split("<")[0].split("::")[-1].split()[-1]
        if name not in expected:
            raise SystemExit(f"{arm}: unexpected kernel {name!r}")
        launches[name].add(r[col["ID"]])
        durations[name] += float(r[col["gpu__time_duration.sum"]].replace(",", "")) / 1e6
        grid[name][r[col["Grid Size"]].strip("() ").replace(" ", "")] += 1
        for m in need:
            if m not in col or r[col[m]] in ("", "n/a"):
                raise SystemExit(f"{arm}: {m} missing")
    for name, count in expected.items():
        if arm.split("-vio")[0] in grids and name in ("attention_prompt_fp8_mma_v3_k_rotated",
                "mxfp8_kv_tiled_mma_kernel", "attention_prompt_fp8_mma_v3_k_rotated_vio",
                "attention_prompt_bf16_tiled", "bf16_kv_tiled_mma_kernel"):
            if dict(grid[name]) != grids[arm.split("-vio")[0]]:
                raise SystemExit(f"{arm}: {name} grids {dict(grid[name])}")
        if len(launches[name]) != count:
            raise SystemExit(f"{arm}: {name} profiled {len(launches[name])} launches, expected {count}")
    summary[arm] = {n: {"launches": len(launches[n]), "profiled_ms_sum": round(durations[n], 4),
                        "grids": dict(grid[n])} for n in expected}
import json
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print(json.dumps(summary))
print("PATTN_NCU_CAPTURE_VALID")
PY
echo "PATTN_NCU_COMPLETE evidence=$OUT"
# Profiled durations are under --set full replay (clocks locked to base); compare ratios, not ms.
