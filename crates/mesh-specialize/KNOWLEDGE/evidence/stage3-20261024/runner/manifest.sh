#!/usr/bin/env bash
# Provenance manifest for the matched ours-vs-NInfer run (Carrack only).
# usage: NINFER_SERVE_ARGS="..." bash manifest.sh OUT_DIR
# Writes OUT_DIR/manifest.json. Exits non-zero when NInfer HEAD or model SHA-256
# differs from the pinned values, or a required binary is missing.
set -euo pipefail
export GIT_PAGER=cat PAGER=cat

out=${1:?usage: manifest.sh OUT_DIR}
R=${R:-/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003}
ours_xtask=${OURS_XTASK:-$R/target/release/xtask}
ptx=${PTX:-$R/target/specialize/probes.ptx}
ninfer=${NINFER:-/home/ndizazzo/dev/oss/ninfer}
ninfer_serve=$ninfer/build/apps/ninfer-serve
ninfer_xtask=${NINFER_XTASK:-/home/ndizazzo/dev/mesh/mesh-llm/target/release/xtask}
model=${MODEL:-/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer}
expected_head=${EXPECTED_NINFER_HEAD:-d44ab58408aa389728cd8b1ee50179527e1f3e0d}
expected_model_sha=74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82

mkdir -p "$out"
for f in "$ours_xtask" "$ptx" "$ninfer_serve" "$ninfer_xtask" "$model"; do
  test -f "$f" || { echo "manifest: missing $f" >&2; exit 2; }
done

sha() { sha256sum "$1" | cut -d' ' -f1; }
first_line() { "$@" 2>&1 | head -1 || true; }

ninfer_head=$(GIT_MASTER=1 git -C "$ninfer" rev-parse HEAD)
ninfer_status=$(GIT_MASTER=1 git -C "$ninfer" status --short)
model_sha=$(sha "$model")

cmake_flags=$(grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CUDA_ARCHITECTURES|CMAKE_CUDA_FLAGS[A-Z_]*|CMAKE_CXX_FLAGS[A-Z_]*|CMAKE_CUDA_COMPILER(_VERSION)?|NINFER_[A-Z0-9_]*):' \
  "$ninfer/build/CMakeCache.txt" 2>/dev/null || echo "CMakeCache.txt unavailable")

bench_lines=$(for b in "$ninfer"/build/bench/ninfer_*_bench; do
  if test -f "$b"; then printf '%s=%s\n' "$(basename "$b")" "$(sha "$b")"; fi
done)

gpu_csv=$(nvidia-smi -i 0 --query-gpu=uuid,name,driver_version,vbios_version,pstate,clocks.gr,clocks.sm,clocks.mem,clocks.max.gr,clocks.max.mem,clocks.applications.graphics,clocks.applications.memory,power.limit,temperature.gpu,memory.total,memory.used --format=csv,noheader)
gpu_clock_policy=$(nvidia-smi -i 0 -q -d CLOCK,PERFORMANCE 2>&1 | grep -Ei 'locked|clocks event|throttle|applications|default' | sed 's/^ *//' || true)

mesh_env=$(env | grep '^MESH_SPECIALIZE_' | sort || true)

M_OUT=$out M_MODEL=$model M_MODEL_SHA=$model_sha M_EXPECTED_MODEL_SHA=$expected_model_sha \
M_NINFER=$ninfer M_HEAD=$ninfer_head M_EXPECTED_HEAD=$expected_head M_STATUS=$ninfer_status \
M_CMAKE=$cmake_flags M_BENCH=$bench_lines M_GPU=$gpu_csv M_CLOCK_POLICY=$gpu_clock_policy \
M_MESH_ENV=$mesh_env M_SERVE_ARGS=${NINFER_SERVE_ARGS:-} \
M_OURS_XTASK=$ours_xtask M_OURS_XTASK_SHA=$(sha "$ours_xtask") \
M_NINFER_XTASK=$ninfer_xtask M_NINFER_XTASK_SHA=$(sha "$ninfer_xtask") \
M_PTX=$ptx M_PTX_SHA=$(sha "$ptx") M_SERVE=$ninfer_serve M_SERVE_SHA=$(sha "$ninfer_serve") \
M_DRIVER=$(nvidia-smi -i 0 --query-gpu=driver_version --format=csv,noheader) \
M_CUDA_SMI=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' || true) \
M_NVCC=$(first_line bash -c 'nvcc --version | tail -2 | tr "\n" " "') \
M_PTXAS=$(first_line bash -c 'ptxas --version | tail -2 | tr "\n" " "') \
M_RUSTC=$(first_line rustc -vV) M_RUSTC_FULL=$(rustc -vV 2>&1 || true) \
M_KERNEL=$(uname -r) M_HOST=$(hostname) M_RUNNER_SHA=$(sha "$(dirname "$0")/run-matched.sh") \
M_STATS_SHA=$(sha "$(dirname "$0")/stats.py") M_MANIFEST_SHA=$(sha "$0") \
python3 - <<'PY'
import json, os
e = os.environ
def kv(text):
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
manifest = {
    "schema": "matched-manifest-v1",
    "host": e["M_HOST"], "kernel": e["M_KERNEL"],
    "model": {"path": e["M_MODEL"], "sha256": e["M_MODEL_SHA"], "expected_sha256": e["M_EXPECTED_MODEL_SHA"],
              "ours_path": e["M_MODEL"], "ninfer_path": e["M_MODEL"], "same_file_both_sides": True},
    "gpu": {"query_csv": e["M_GPU"], "driver": e["M_DRIVER"], "clock_policy": e["M_CLOCK_POLICY"].splitlines()},
    "toolchain": {"cuda_driver_api": e["M_CUDA_SMI"], "nvcc": e["M_NVCC"], "ptxas": e["M_PTXAS"],
                  "rustc": e["M_RUSTC_FULL"].splitlines()},
    "ours": {"xtask": e["M_OURS_XTASK"], "xtask_sha256": e["M_OURS_XTASK_SHA"],
             "ptx": e["M_PTX"], "ptx_sha256": e["M_PTX_SHA"],
             "mesh_specialize_env_at_manifest": kv(e["M_MESH_ENV"])},
    "ninfer": {"source": e["M_NINFER"], "git_head": e["M_HEAD"], "expected_head": e["M_EXPECTED_HEAD"],
               "git_status_short": e["M_STATUS"].splitlines(), "cmake_cache": e["M_CMAKE"].splitlines(),
               "serve": e["M_SERVE"], "serve_sha256": e["M_SERVE_SHA"], "serve_args": e["M_SERVE_ARGS"],
               "bench_sha256": kv(e["M_BENCH"]),
               "driver_xtask": e["M_NINFER_XTASK"], "driver_xtask_sha256": e["M_NINFER_XTASK_SHA"]},
    "scripts": {"run-matched.sh": e["M_RUNNER_SHA"], "stats.py": e["M_STATS_SHA"], "manifest.sh": e["M_MANIFEST_SHA"]},
}
manifest["checks"] = {"ninfer_head_matches": e["M_HEAD"] == e["M_EXPECTED_HEAD"],
                      "model_sha_matches": e["M_MODEL_SHA"] == e["M_EXPECTED_MODEL_SHA"]}
path = os.path.join(e["M_OUT"], "manifest.json")
with open(path, "x", encoding="utf-8") as handle:
    json.dump(manifest, handle, indent=2)
print(path)
PY

if test "$ninfer_head" != "$expected_head"; then
  echo "manifest: NInfer HEAD $ninfer_head != $expected_head" >&2; exit 3
fi
if test "$model_sha" != "$expected_model_sha"; then
  echo "manifest: model sha256 $model_sha != $expected_model_sha" >&2; exit 4
fi
