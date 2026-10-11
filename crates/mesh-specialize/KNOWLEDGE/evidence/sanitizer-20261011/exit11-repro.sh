#!/usr/bin/env bash
# Bisect the exit-11 failure of graph-mode MTP4 speculation under synccheck/racecheck
# (finding stream-verify-gdn-recurrent-20261008, "Open item"). Carrack only.
#
# usage: [STAGES="plain graph scope rows tools gdb"] [OUT=16] bash exit11-repro.sh TRIAL_NAME
#   plain  no sanitizer: graphs on, graphs on + CUDA_LAUNCH_BLOCKING=1 (expect 0 both)
#   graph  synccheck: both graphs / verify graph only / decode graph only / no graphs
#   scope  synccheck, both graphs: no kernel instrumented, gdn_recurrent_ninfer only,
#          everything, everything but gdn_recurrent_ninfer, GDN_DECODE_SCHEDULE=baseline,
#          --launch-count 1 / 64
#   rows   plain runs record launches_by_rows (verify graph keys 2..5) for mtp1/mtp4 and
#          OUT in ROWS_OUTS; then synccheck with speculation off (1 row), mtp1 (2), mtp4 (5)
#   tools  memcheck, memcheck --check-device-heap no, initcheck, racecheck (launch-count 4),
#          synccheck --target-processes application-only / all, synccheck + CUDA_LAUNCH_BLOCKING=1
#   gdb    synccheck --target-processes all around `gdb -batch` so the faulting host frame
#          is printed (diagnostic; gdb itself can perturb the run)
# Every non-zero run gets NAME.crash.txt (coredumpctl, kernel log, Xid lines, local core
# files). REGEX_DEFAULT overrides the default kernel filter (gdn_recurrent_ninfer, as in
# the original san-rver.sh run). Results land in TRIAL/summary.tsv like san.sh.
set -u
SAN_LIB=1
# shellcheck source=san.sh
source "$(cd "$(dirname "$0")" && pwd)/san.sh"

regex_default=${REGEX_DEFAULT:-gdn_recurrent_ninfer}
both=(MESH_SPECIALIZE_DECODE_GRAPH=on MESH_SPECIALIZE_VERIFY_GRAPH=on)

san_post_hook() { # name t0 rc
  local name=$1 t0=$2 rc=$3 out=$1.crash.txt
  [ "$rc" = 0 ] && return 0
  {
    echo "# $name rc=$rc since=@$t0 ($(date -d "@$t0" -Is))"
    echo "## coredumpctl"
    coredumpctl --no-pager list --since="@$t0" 2>&1 | tail -20
    coredumpctl --no-pager info --since="@$t0" 2>&1 | head -200
    echo "## kernel log"
    journalctl -k --no-pager --since="@$t0" 2>&1 | tail -60 || dmesg -T 2>&1 | tail -60
    echo "## Xid / segfault lines"
    { journalctl -k --no-pager --since="@$t0" 2>/dev/null || dmesg -T 2>/dev/null; } |
      grep -aiE 'xid|nvrm|segfault|general protection|traps:' | tail -20
    echo "## local core files"
    ls -la core* 2>/dev/null
  } > "$out" 2>&1
  coredumpctl --no-pager --since="@$t0" -o "$name.core" dump > /dev/null 2>&1 &&
    echo "core saved: $name.core" >> "$out"
  return 0
}

mtp4() { san_bench pg19-512 "$OUT"; CASE_ENV=(MESH_SPECIALIZE_SPECULATION=mtp4 "$@"); }

run_one() { # name tool [REGEX] ; CASE_ENV/CMD already set
  local name=$1 tool=$2
  REGEX=${3-$regex_default} san_run "$name" "$tool"
}

stage_plain() {
  mtp4 "${both[@]}"; run_one plain-graphs plain
  RUN_ENV=CUDA_LAUNCH_BLOCKING=1 run_one plain-graphs-blocking plain
}

stage_graph() {
  mtp4 "${both[@]}"; run_one graph-both synccheck
  mtp4 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=on; run_one graph-verify-only synccheck
  mtp4 MESH_SPECIALIZE_DECODE_GRAPH=on MESH_SPECIALIZE_VERIFY_GRAPH=off; run_one graph-decode-only synccheck
  mtp4 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off; run_one graph-none synccheck
}

stage_scope() {
  mtp4 "${both[@]}"
  run_one scope-nokernel synccheck '^__no_kernel_matches__$'
  run_one scope-gdn synccheck gdn_recurrent_ninfer
  run_one scope-all synccheck ''
  REGEX_EXCLUDE=gdn_recurrent_ninfer run_one scope-all-but-gdn synccheck ''
  SAN_EXTRA="--launch-count 1" run_one scope-launch1 synccheck
  SAN_EXTRA="--launch-count 64" run_one scope-launch64 synccheck
  mtp4 "${both[@]}" MESH_SPECIALIZE_GDN_DECODE_SCHEDULE=baseline
  run_one scope-gdn-baseline synccheck gdn_recurrent
}

stage_rows() {
  local spec out
  for spec in mtp1 mtp4; do
    for out in ${ROWS_OUTS:-2 3 4 5 6 16}; do
      san_bench pg19-512 "$out"; CASE_ENV=("MESH_SPECIALIZE_SPECULATION=$spec" "${both[@]}")
      run_one "rows-$spec-o$out" plain
      [ -n "${DRY_RUN:-}" ] || printf '%s\t%s\n' "rows-$spec-o$out" \
        "$(jq -c '[.. | objects | select(has("launches_by_rows")) | .launches_by_rows] | .[0]' \
          "rows-$spec-o$out.json" 2>/dev/null)" >> rows-launches.tsv
    done
  done
  san_bench pg19-512 "$OUT"
  CASE_ENV=(MESH_SPECIALIZE_SPECULATION=off MESH_SPECIALIZE_DECODE_GRAPH=on); run_one rows1-decode synccheck
  CASE_ENV=(MESH_SPECIALIZE_SPECULATION=mtp1 "${both[@]}"); run_one rows2-mtp1 synccheck
  CASE_ENV=(MESH_SPECIALIZE_SPECULATION=mtp4 "${both[@]}"); run_one rows5-mtp4 synccheck
}

stage_tools() {
  mtp4 "${both[@]}"
  run_one tool-memcheck memcheck
  SAN_EXTRA="--check-device-heap no" run_one tool-memcheck-noheap memcheck
  run_one tool-initcheck initcheck
  run_one tool-racecheck racecheck
  SAN_EXTRA="--target-processes application-only" run_one tool-sync-apponly synccheck
  SAN_EXTRA="--target-processes all" run_one tool-sync-allproc synccheck
  RUN_ENV=CUDA_LAUNCH_BLOCKING=1 run_one tool-sync-blocking synccheck
}

stage_gdb() {
  local inner
  mtp4 "${both[@]}"
  inner=("${CMD[@]}") # san_run appends --output after the program arguments
  CMD=(gdb -q -batch -ex 'set pagination off' -ex 'handle SIGSEGV stop print' -ex run
    -ex 'info threads' -ex 'thread apply all bt 30' -ex 'info sharedlibrary' -ex 'info registers'
    -ex 'x/8i $pc' --args "${inner[@]}")
  SAN_EXTRA="--target-processes all" run_one gdb-sync synccheck
}

main() {
  local st
  ulimit -c unlimited 2>/dev/null
  san_setup "${1:?usage: exit11-repro.sh TRIAL_NAME}"
  sha256sum "$0" >> hashes.txt 2>/dev/null
  for st in ${STAGES:-plain graph scope rows tools gdb}; do
    case $st in
      plain|graph|scope|rows|tools|gdb) "stage_$st" ;;
      *) echo "exit11: unknown stage $st" >&2 ;;
    esac
  done
  san_finish
}

main "$@"
