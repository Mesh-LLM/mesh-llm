# Sanitizer runner and exit-11 investigation (2026-10-11)

Scripts for Carrack. Nothing here has run yet; this directory holds the plan and
harness. The parent runs them, then records results in a finding.

## Prior evidence

`findings/stream-verify-gdn-recurrent-20261008.md` (open item) and
`evidence/stream-verify-gdn-recurrent-20261008/`:

| Trial | Setup | Exit |
| --- | --- | --- |
| `rver-san-20261008` | mtp4, graphs default (on), story-128, OUT=12, regex `gdn_recurrent_ninfer` | memcheck 0, synccheck 11, racecheck 11 |
| `rver-sync-20261008` | same, synccheck only | 11 after ~70 s |
| `rver-sync-nograph-20261008` | graphs off | synccheck 0 |
| `rver-sync-nospec-20261008` | speculation off | synccheck 0 |
| `rver-sync-base-20261008` | `GDN_DECODE_SCHEDULE=baseline` | synccheck 0 |
| `rver-race-nograph-20261008` | graphs off | racecheck 0 |

In every exit-11 log the sanitizer prints `Error: process didn't terminate
successfully`, `Target application returned an error`, and `0 errors` /
`0 hazards`. The output JSON is 0 bytes, so the process died before it wrote
results. The scripts store no core dump, kernel log or backtrace. Exit 11 is
the code the sanitizer passes on from its target. SIGSEGV would normally show
as 139 through a shell, so 11 most likely means the child itself died from
signal 11 and the sanitizer reported the signal number as its exit code. That
is still unconfirmed. Every later sanitizer pass on the spec path, through
2026-10-10 (batch-a, native NVFP4/GDN-conv/attention layout), ran with
`DECODE_GRAPH=off VERIFY_GRAPH=off`, so this case has not been run again since
2026-10-08.

## Usage

```sh
# Full matrix, default switches, all three tools:
bash san.sh san-20261011-a
# Switch matrix (`all` = default + each switch alone) with racecheck windows:
SWITCHES=all TOOLS=racecheck RACE_COUNT=8 RACE_SKIP=200 bash san.sh san-20261011-race
# Combined switches with a label, one case:
SWITCHES="combo:DEVICE_POOL=on,MTP_DEVICE_ROUND=on,GDN_FUSED_RECORD=on" CASES=mtp4-pg19 bash san.sh san-combo
# Print commands only (no GPU, no unit changes, temp trial dir):
DRY_RUN=1 SWITCHES=all bash san.sh dry
# Exit-11 bisect, all stages or a subset:
bash exit11-repro.sh exit11-20261011-a
STAGES="plain graph" bash exit11-repro.sh exit11-20261011-b
```

Cases: `decode-nograph`, `decode-graph` (speculation off, pg19-512, OUT=16),
`mtp4-pg19` (graphs at default), `mtp4-pg19-nograph` (opt-in), `prefill-pg19`
(OUT=2), `chunk-wiki2k` (`qwen-chunked-bench`, chunk 2048, needs
`tokens-wiki-2k.txt` or `matched-prompts.json` in the work dir).

Each `SWITCHES` entry sets an env var (missing `MESH_SPECIALIZE_` prefixes are
added). The binary rejects unknown values with `must be ...`, and `summary.tsv`
shows that error under `app-error` with the message in `detail`. As of this
worktree, `MTP_SESSION_WORKSPACE`, `KV_FP8_DIRECT` and `DECODE_CODEGEN` do not
appear in the sources: unset names are ignored, and an empty switch then just
reruns `default`. `DECODE_NORM` accepts `wide|legacy` here, not `fused`.
Before trusting a switch row, check its value against the binary in `hashes.txt`.

Outputs per trial (`$R/target/specialize/NAME/`): `summary.tsv` (name, tool,
exit, verdict, parsed ERROR/RACECHECK SUMMARY, target-error flag, seconds,
last error line), `exits.txt`, `NAME.{log,json,env,cmd}`, `hashes*.txt`,
`sanitizer-version.txt`, `core-setup.txt`, `qwen-initial.txt`,
`qwen-restored.txt`. `exit11-repro.sh` adds `NAME.crash.txt` (coredumpctl,
kernel log, Xid/segfault lines), `NAME.core` when systemd-coredump caught one,
and `rows-launches.tsv`.

Verdicts: 0 `clean`, 97 `sanitizer-reported` (`--error-exitcode 97`), 1
`app-error`, 11 `exit-11`, 124 `timeout`, 137 `killed`, >128 `signal-N`.

Restoration: `gpu_exclusive_begin` from the work dir owns the unit stop/restore
for `ninfer-qwen38` and `battlecity-comfy`. `san.sh` chains its own EXIT trap
after that one. If `ninfer-qwen38` was active at start and is not active
afterwards, the trap starts it and polls `:1235/health` for up to 5 minutes. It
never starts a unit that was inactive at the start.

## Exit-11 decision tree

Run `exit11-repro.sh` with all stages (about 20 sanitizer runs; most take
minutes because instrumentation is narrowed to one kernel). Then read
`summary.tsv`.

1. **Does `plain-graphs` (no sanitizer) exit 0?**
   - No: the app crashes with no instrumentation. That is an app bug. Go to
     `plain-graphs.crash.txt` / core, then 4.
   - Yes: continue.
2. **Does `graph-both` reproduce 11?** If it does not, the failure depends on
   the prompt or output length (the original used story-128, OUT=12). Rerun
   with `san.sh` `CASES=mtp4-pg19` and story-128 by editing `san_case`, or with
   OUT=12. Stop if it still does not reproduce, and record "not reproducible on
   binary <sha>".
3. **Which graph triggers it?** (`graph-verify-only`, `graph-decode-only`,
   `graph-none`)
   - Only the verify graph (and both): the multi-row verify capture/replay
     (`verify_graph_exec.rs`, 2..5 rows) under instrumentation. Continue.
   - Only the decode graph: M=1 decode graph. The same questions apply to
     `decode_graph.rs`.
   - Neither alone, only both together: a graph-update interaction
     (re-capture / exec update after the session or capacity changes). Look at
     node-parameter updates.
4. **Does instrumenting nothing still crash?** (`scope-nokernel`)
   - Yes: the sanitizer's graph/driver interception crashes or exposes the app
     with no kernel patched. If `scope-launch1` and `tool-memcheck` also pass,
     but synccheck/racecheck crash while instrumenting no kernel, that points
     strongly to a **tooling defect** (the synccheck/racecheck graph-launch
     hooks). Confirm with `tool-sync-blocking` and `tool-sync-allproc`, then get
     the backtrace from `gdb-sync.log`. If the top frames are inside
     `libsanitizer-*.so` / `libTreeLauncher*` / `libcuda` callbacks with app
     frames only below `cuGraphLaunch`/`cuGraphExecUpdate`, file it as a tooling
     defect and qualify the graphs with memcheck plus a graphs-off
     synccheck/racecheck. That combination already passes.
   - No (only crashes when kernels are instrumented): continue.
5. **Is it specific to `gdn_recurrent_ninfer`?** (`scope-gdn`,
   `scope-all-but-gdn`, `scope-gdn-baseline`)
   - Crashes only when `gdn_recurrent_ninfer` is instrumented, and baseline
     passes: the patched NInfer kernel inside a graph. Possible causes are
     register/shared-memory pressure from instrumentation changing launch
     viability (check `.log` for `CUDA_ERROR_INVALID_VALUE` /
     `LAUNCH_OUT_OF_RESOURCES` before the exit), or a dynamic shared-memory
     attribute that graph capture holds but the patched kernel exceeds. Either
     way the app is fragile. To rule out the app, compare `x/8i $pc` and the
     frames in `gdb-sync.log`. A host SIGSEGV in our code (a stale pointer in a
     node param, a `Function` handle used after a module reload) is an **app
     bug**.
   - Crashes for any instrumented kernel: the problem is generic graph +
     instrumentation. Use 4's backtrace test to separate app from tooling.
6. **Row dependence** (`rows-launches.tsv`, `rows1-decode`, `rows2-mtp1`,
   `rows5-mtp4`): if mtp1 (2-row verify graph) passes and mtp4 fails, find
   which row keys mtp4 launched (`launches_by_rows`). Then cut OUT until
   `rows-mtp4-oN` launches only one key and rerun synccheck on that OUT. The
   smallest OUT that still crashes is the minimal reproducer.
7. **Launch window**: if `scope-launch1` passes and `scope-launch64` fails, add
   `RACE_SKIP`/`--launch-skip` bisection with `san.sh` on the single failing
   case until one launch index remains.
8. **Memory side**: if `tool-memcheck-noheap` differs from `tool-memcheck`, or
   `tool-initcheck` reports, treat that as an app bug no matter what 4 showed.
   Read the first reported address and kernel.

Call it an app bug when any of these hold: a no-sanitizer crash, a core with the
faulting frame in `xtask`/`mesh_specialize` code, a CUDA error logged before the
exit, or memcheck/initcheck findings. Call it a tooling defect when the run
crashes with no kernel instrumented, the faulting frames are inside sanitizer
libraries, memcheck and the uninstrumented run are clean, and graphs-off
sync/race are clean. Record the sanitizer version (`sanitizer-version.txt`) and
driver in the finding either way.

## Limits

- No cores have been captured before. `core-setup.txt` records
  `core_pattern` and `ulimit -c`. With systemd-coredump, `systemd-run --scope`
  inherits the shell's limit, which `exit11-repro.sh` raises to unlimited when
  the hard limit allows.
- The gdb stage stacks gdb under the sanitizer with `--target-processes all`.
  If that combination hangs or changes the outcome, drop it and read the core
  with `gdb xtask NAME.core` instead.
- `REGEX_DEFAULT` keeps the original narrow filter. Whole-model racecheck runs
  out of host RAM (see `stream-eos-20261006/san-race.sh`), so `san.sh` keeps
  racecheck windowed (`RACE_COUNT`, default 4).
