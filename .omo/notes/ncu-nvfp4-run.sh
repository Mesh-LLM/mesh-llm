#!/usr/bin/env bash
# Parent-only GPU measurement. Helpers must NOT execute this script.
# On Carrack: EVIDENCE_ROOT=/data/parity4-evidence-20261025/ncu-nvfp4-NEW bash this-file
set -euo pipefail
: "${EVIDENCE_ROOT:?Set EVIDENCE_ROOT to a new absolute evidence directory}"
[[ $EVIDENCE_ROOT == /* ]] || { printf 'EVIDENCE_ROOT must be absolute\n' >&2; exit 2; }

# Bound everything, including lock acquisition, replay, and CSV export, to <20 min.
# GNU timeout terminates this process group, including ncu and its own target only.
if [[ ${1-} != --under-deadline ]]; then
    exec timeout --signal=TERM --kill-after=15s 1140s bash "$0" --under-deadline
fi
exec 9<>/tmp/mesh-specialize-gpu0.lock
flock -w 30 9 || { printf 'GPU0 busy; no profiling started\n' >&2; exit 75; }

RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
BUNDLE="$RT/head-bundle-a5e57a21db"
PROMPT="$RT/inputs/pg19-8k.txt"
ARTIFACT=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
OUT=$EVIDENCE_ROOT
NCU=${NCU:-}
if [[ -z $NCU ]]; then
    for candidate in /opt/cuda-12.8/bin/ncu /usr/local/cuda/bin/ncu /opt/cuda/bin/ncu; do
        if [[ -x $candidate ]]; then NCU=$candidate; break; fi
    done
fi
[[ -n $NCU && -x $NCU ]] || { printf 'Set NCU to the Nsight Compute executable\n' >&2; exit 2; }
for command in jq python3 sha256sum; do command -v "$command" >/dev/null; done
[[ -x $BUNDLE/xtask && -r $BUNDLE/probes.ptx && -r $PROMPT && -r $ARTIFACT ]]
SCRIPT=$(readlink -f "${BASH_SOURCE[0]}")
mkdir "$OUT" # Refuse to overwrite previous evidence.
trap 'printf "%s\n" "$?" > "$OUT/exit-code.txt"' EXIT
cd "$RT"
export PATH="/opt/cuda/bin:$PATH"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0
export MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_CANONICAL_TARGET=off
export MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_SPECULATION=mtp4
export MESH_SPECIALIZE_SPECULATION_STOP=none MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
export TMPDIR="$OUT/tmp" CUDA_CACHE_PATH="$OUT/cuda-cache" XDG_CACHE_HOME="$OUT/cache"
mkdir "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"

printf '%s  %s\n' \
    9c7543cc0bc251f50380db69db973ca28bd1f4ebd7785dba1d0fb4cee21536ff "$BUNDLE/xtask" \
    6f6fce4c6b76e14612d57aaffe813baf08cdde36caeff65e5efdbb87c47f7799 "$BUNDLE/probes.ptx" \
    | sha256sum --check > "$OUT/bundle-check.txt"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$PROMPT" "$SCRIPT" > "$OUT/inputs.sha256"
env | LC_ALL=C sort | grep -E '^(MESH_SPECIALIZE_|CUDA_|TMPDIR=|XDG_CACHE_HOME=)' > "$OUT/environment.txt"
"$NCU" --version > "$OUT/ncu-version.txt"
"$NCU" --list-sections > "$OUT/ncu-sections.txt"
ptxas --version > "$OUT/ptxas-version.txt"
ptxas -v -arch=sm_120a \
    --entry nvfp4_swiglu_small_t_w8s2_ninfer_silu,nvfp4_verify_down_add_v2 \
    "$BUNDLE/probes.ptx" -o "$OUT/selected.cubin" > "$OUT/ptxas.log" 2>&1

# Exactly 56 NVFP4 layers/verify round, two matched entries/layer. No prompt
# prefill or native-MTP kernel matches. Six-output warmup has at most five
# verifies. Skip eight full pairs-of-entry rounds, then sample eight layers.
# --launch-skip counts matches, NOT all graph nodes. Keep the two names together.
SKIP=896
COUNT=16
FILTER='regex:^(nvfp4_swiglu_small_t_w8s2_ninfer_silu|nvfp4_verify_down_add_v2)$'
sections=(SpeedOfLight Occupancy MemoryWorkloadAnalysis WarpStateStats LaunchStats SchedulerStats)
section_args=()
for section in "${sections[@]}"; do
    grep -q "^${section}[[:space:]]" "$OUT/ncu-sections.txt"
    section_args+=(--section "$section")
done
bench=("$BUNDLE/xtask" specialize qwen-model-bench
    --artifact "$ARTIFACT" --tokens "@$PROMPT" --output-tokens 64
    --repetitions 1 --ptx "$BUNDLE/probes.ptx" --device 0
    --output "$OUT/bf16.json" --capacity 40960)
profile=("$NCU" --config-file 0 --target-processes application-only --devices 0
    --kernel-name-base function --kernel-name "$FILTER"
    --launch-skip "$SKIP" --launch-count "$COUNT" --graph-profiling node
    --replay-mode application --app-replay-mode strict --app-replay-match all
    --cache-control none --clock-control none --check-exit-code yes
    "${section_args[@]}" --export "$OUT/bf16" "${bench[@]}")
printf '%q ' "${profile[@]}" > "$OUT/command.txt"
printf '\n' >> "$OUT/command.txt"
"${profile[@]}" > "$OUT/profile.log" 2>&1
[[ -s $OUT/bf16.ncu-rep ]]
jq -e '.completed == true and .warmup.output_tokens == 6 and
    (.warmup.speculation.rounds >= 1 and .warmup.speculation.rounds <= 5) and
    (.repetitions | length) == 1 and
    (.repetitions[0].generated_token_ids | length) == 64 and
    .repetitions[0].speculation.rounds >= 13' "$OUT/bf16.json" > /dev/null

# Import is CPU-only. Keep individual launches as well as per-entry summaries.
"$NCU" --config-file 0 --import "$OUT/bf16.ncu-rep" --page raw --csv \
    --print-units base --log-file "$OUT/raw.csv" > "$OUT/export-raw.log" 2>&1
"$NCU" --config-file 0 --import "$OUT/bf16.ncu-rep" --page raw --csv \
    --print-units base --print-summary per-kernel --log-file "$OUT/summary.csv" \
    > "$OUT/export-summary.log" 2>&1
"$NCU" --config-file 0 --import "$OUT/bf16.ncu-rep" --page details --csv \
    --log-file "$OUT/sections.csv" > "$OUT/export-sections.log" 2>&1

# A successful profiler exit with zero matching kernels is not a successful gate.
python3 - "$OUT/raw.csv" <<'PY'
import csv
import sys
from collections import defaultdict

names = {
    "nvfp4_swiglu_small_t_w8s2_ninfer_silu": 2176,
    "nvfp4_verify_down_add_v2": 640,
}
launches = defaultdict(set)
metrics = defaultdict(set)
with open(sys.argv[1], newline="") as stream:
    for row in csv.DictReader(stream):
        name = row.get("Kernel Name", "")
        if name not in names:
            raise SystemExit(f"Unexpected kernel in raw CSV: {name!r}")
        launches[name].add(row["ID"])
        value = row.get("Metric Value", "")
        if value and value.lower() not in {"n/a", "nan", "not available"}:
            metrics[name].add(row["Metric Name"])
        if row["Metric Name"] == "launch__grid_size":
            if float(value.replace(",", "")) != names[name]:
                raise SystemExit(f"Wrong grid for {name}: {value}")
required = {
    "launch__registers_per_thread", "launch__grid_size",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
}
for name in names:
    if len(launches[name]) != 8:
        raise SystemExit(f"Expected eight profiles of {name}, got {len(launches[name])}")
    missing = required - metrics[name]
    if missing:
        raise SystemExit(f"Missing usable gate metrics for {name}: {sorted(missing)}")
print("NVFP4_CAPTURE_VALID: 8 launches per entry, expected grids, gate metrics present")
PY
printf 'NVFP4_NCU_COMPLETE evidence=%s\n' "$OUT"
# This collects a decision gate, not an unprofiled timing or correctness certificate.
