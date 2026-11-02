#!/usr/bin/env bash
set -uo pipefail
TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu
export TMPDIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target RUSTUP_TOOLCHAIN=nightly-2026-09-25
export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH"
O=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/fp8-shared-wire-gates-20261029; mkdir -p $O
(
exec 8>/tmp/mesh-specialize-build.lock; flock -n 8 || { echo LOCK_BUSY; exit 3; }
cd /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-equiv-integrated-20261026
cargo fmt -p mesh-specialize -- --check > $O/fmt.log 2>&1; f=$?
just with-lld cargo test -p mesh-specialize --lib canonical_ > $O/test.log 2>&1; t=$?
just with-lld cargo clippy -p mesh-specialize --all-targets -- -D warnings > $O/clippy.log 2>&1; k=$?
just with-lld cargo build --release -p xtask > $O/build.log 2>&1; b=$?
echo "WIRE_GATES fmt=$f test=$t clippy=$k build=$b"
[[ $f == 0 && $t == 0 && $k == 0 && $b == 0 ]]
) || exit 1
B=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/fp8-shared-wire-bundle; mkdir -p $B
cp /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target/release/xtask $B/xtask; cp /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/fp8-shared-tokens-ptx-20261029/probes.ptx $B/probes.ptx; (cd $B && sha256sum xtask probes.ptx > SHA256SUMS)
OUT=/data/parity4-evidence-20261025/shared-fp8-request-ab; mkdir "$OUT"
export TMPDIR="/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/shared-fp8-ab" CUDA_CACHE_PATH="/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/shared-fp8-ab/cuda" XDG_CACHE_HOME="/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/shared-fp8-ab/cache"; mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock; flock -w 7200 9
[[ $(docker ps --format '{{.Names}}' | grep -c comfyui-mcp) == 0 ]]
sha256sum $B/xtask $B/probes.ptx "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
export MESH_SPECIALIZE_CANONICAL_TARGET=on MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2
export MESH_SPECIALIZE_SPECULATION=mtp4 MESH_SPECIALIZE_DECODE_GRAPH=auto MESH_SPECIALIZE_VERIFY_GRAPH=auto
export MESH_SPECIALIZE_CANONICAL_SHARED_DOWN=on MESH_SPECIALIZE_CANONICAL_SHARED_SWIGLU=on
for kv in bf16 fp8; do
  export MESH_SPECIALIZE_KV_DTYPE=$kv
  for pair in 0 1 2 3 4 5 6; do
    order='off on'; (( pair % 2 == 0 )) || order='on off'
    for arm in $order; do
      MESH_SPECIALIZE_CANONICAL_SHARED_FP8=$arm timeout --kill-after=30s 1800 $B/xtask specialize qwen-model-bench \
        --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer --tokens "@/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs/pg19-8k.txt" --output-tokens 256 \
        --repetitions 1 --ptx $B/probes.ptx --device 0 --output "$OUT/$kv-$pair-$arm.json" --capacity 40960 > "$OUT/$kv-$pair-$arm.log" 2>&1
    done
    echo "AB_PAIR_DONE kv=$kv pair=$pair"
  done
done
echo SHARED_FP8_AB_DONE
