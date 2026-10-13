#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
mkdir -p "$root/bin" "$root/out/inputs" "$root/out/raw" "$root/out/mem"
export FIXTURE_ROOT=$root
export PATH="$root/bin:$PATH"

cat > "$root/bin/systemd-run" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == --user && $2 == --scope && $3 == --quiet && $4 == -p && $5 == MemoryMax=32G ]] || exit 80
shift 5
[[ $1 == timeout && $2 == --kill-after=30s && $3 == 1800 ]] || exit 81
shift 3
[[ $1 == "$FIXTURE_ROOT/xtask" ]] || exit 82
shift
printf '%s\0' "$@" > "$FIXTURE_ROOT/bench-args"
STUB
cat > "$root/bin/python3" <<'STUB'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == "$FIXTURE_ROOT/stats.py" && $2 == sample-ours ]] || exit 83
printf '%s\0' "${@:3}" > "$FIXTURE_ROOT/collector-args"
STUB
chmod +x "$root/bin/systemd-run" "$root/bin/python3"

awk '
  /^cfg_mode\(\)/ { capture = 1 }
  /^run_ours_block\(\)/ { capture = 0 }
  capture { print }
' "$here/run-matched.sh" > "$root/actual-function.sh"

export OUT_DIR="$root/out" STATS_PATH="$root/stats.py" MODEL_PATH="$root/model" PTX_PATH="$root/probes.ptx"
export XTASK_PATH="$root/xtask"
touch "$MODEL_PATH" "$PTX_PATH" "$OUT_DIR/inputs/input.txt"
for capacity in 40960 12345; do
  export CAPACITY=$capacity
  bash -c '
    set -euo pipefail
    out=$OUT_DIR stats=$STATS_PATH model=$MODEL_PATH ptx=$PTX_PATH xtask=$XTASK_PATH
    samples=$FIXTURE_ROOT/samples.jsonl OUTPUT_TOKENS=256 FP8_KV_OURS=off
    OURS_FASTEST_ENV=spec=mtp4 OURS_FASTEST_LONG_ENV=spec=mtp4
    prog() { :; }
    start_sampler() { :; }
    stop_sampler() { :; }
    cfg_mode() { case $1 in fastest) printf fastest ;; *) printf "%s" "${1%%-*}" ;; esac; }
    cfg_kv() { case $1 in fastest) printf fastest ;; *) printf "%s" "${1#*-}" ;; esac; }
    source "$FIXTURE_ROOT/actual-function.sh"
    run_ours_one mtp0-bf16 input 106 1 AB 0
  '
  bench=()
  while IFS= read -r -d '' argument; do bench+=("$argument"); done < "$root/bench-args"
  found_output=0 found_capacity=0
  for ((index=0; index<${#bench[@]}; index++)); do
    if [[ ${bench[index]} == --output ]]; then
      [[ ${bench[index+1]} == "$OUT_DIR/raw/ours-mtp0-bf16-input-rep1.json" ]]
      [[ ${bench[index+2]} == --capacity && ${bench[index+3]} == "$capacity" ]]
      found_output=1 found_capacity=1
    fi
  done
  [[ $found_output == 1 && $found_capacity == 1 ]]
  collector=()
  while IFS= read -r -d '' argument; do collector+=("$argument"); done < "$root/collector-args"
  found_expectation=0
  for ((index=0; index<${#collector[@]}; index++)); do
    if [[ ${collector[index]} == --expect-capacity ]]; then
      [[ ${collector[index+1]} == "$capacity" ]]
      found_expectation=1
    fi
  done
  [[ $found_expectation == 1 ]]
  printf 'PASS capacity %s: bench=%s collector=%s\n' "$capacity" "$capacity" "$capacity"
done
