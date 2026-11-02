# d712 default-attention-OFF collection

Prepared locally; no remote/GPU commands executed. Use Bash 4+ and the
parent-owned serial GPU slot. Helper: `racecheck-current-collect.sh`.

## Frozen identities and separate runner overlay

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
B=$RT/attention-bundle-d712954489
S=$RT/attention-source-d712954489
export RUNNER_E=${RUNNER_E:?absolute separately staged evidence-only runner/checker directory}
E=$RUNNER_E
[[ $E == /* && -r $E/run-qualification.sh && -r $E/racecheck-validation/check.py ]]
source "$E/run-qualification.sh"
declare -F racecheck_coverage >/dev/null
REPLAY=$RT/tmp/replay-linux-target/release/xtask
MODEL=/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
PROMPT=$RT/inputs/wiki-32k.txt
COLLECT=$RT/racecheck-current-collect.sh
export NSYS=$(command -v nsys)
[[ $NSYS == /* && -x $NSYS ]]
export GPU_LOCK_WAIT=86400
sha256sum "$B/xtask" "$B/probes.ptx" "$REPLAY" "$MODEL" "$PROMPT" \
  "$E/run-qualification.sh" "$E/racecheck-validation/check.py"
```

Parent stages the reviewed evidence-only 8bb15bd613 runner/checker overlay
separately and copies the helper to `$COLLECT`. Never modify `$S`, whose source
is hashed by the matrix, or the frozen bundle. `RUNNER_E` is mandatory, absolute,
and checked for the runner, checker, and sourced admission function. Parent
independently authenticates the 320d replay binary. The path above follows the
supplied RT/tmp location; if `/tmp/replay-linux-target/release/xtask` was intended,
resolve it explicitly and use that same authenticated path in all sidecars.

Empty explicit selectors `{}` preserve d712 defaults. Parent verifies attention
is default OFF in this exact bundle. Do not explicitly set the attention flag:
current legacy reuse rejects nonempty candidate overrides. The helper clears
inherited MESH variables and sets stream/2048/KV/both graph modes; canonical
is off. Keep these identical in final admission.

Each invocation obtains `/tmp/mesh-specialize-gpu0.lock` using
`flock -w "${GPU_LOCK_WAIT:-0}" 9`. The parent can queue once with 86400;
default is immediate refusal. After locking, runner `snapshot_environment`
requires comfyui stopped and records container/service states. An EXIT trap
records after-state, compares services/containers, and fails on changes or probe
errors. All probes are read-only; no service writes occur. The lock is held
through the postcheck.

## 1. Trace, global dump, SASS

Choose one new absolute collection root, never an existing one:

```bash
C=$RT/evidence/racecheck-current-d712-20261102
mkdir "$C"
for kv in bf16 fp8; do
  for graph in off auto; do
    bash "$COLLECT" trace "$kv" "$graph" "$C/trace-$kv-$graph"
  done
done
```

The exact one-element case is 2049 prompt tokens, 2048 chunk rows, capacity
40960, 16 outputs, fresh path, depth 4, requested KV/graph, no stop tokens,
failure none. The helper uses existing verified command shapes:

- nsys `profile --trace=cuda --cuda-graph-trace=node --sample=none
  --cpuctxsw=none --force-overwrite=false --export=sqlite`.
- Unfiltered memcheck `--error-exitcode 3 --dump-kernel-launches --print-limit 0
  --show-backtrace no --log-file`, with no launch caps.
- `ptxas --gpu-name sm_120a --verbose ... --output-file`, then `nvdisasm`.

Retain `.nsys-rep`, SQLite, every `.command`/log, `global.dump`, native reports
and snapshots, cubin, assembler log, and `sass.log`. Parent verifies sm_120a
matches actual GPU and any PTX preparation/JIT settings match the disassembly.
Installed nsys is discovered and versions recorded, not assumed from an old path.
Source shapes were read in `inspect-c8-pipeline-offline.sh` and retained
`fp8-verify-path-check-20261017/remote/.../run.sh`.

Trace-native must exit 0, report one passing case, and satisfy `case_passed`
exact ordinary boundary admission. Globaldump separately records the process
exit in `globaldump.exit` and requires a clean memcheck summary in `global.dump`.
It accepts for instrumentation inventory only either an exact boundary receipt
with exit 0, or exit 0/1 with the unchanged `memcheck_only_identity_drift`
predicate. `globaldump.scope.txt` labels the latter explicitly. A drifted report
is not numerical evidence and remains rejected by native replay; never use it
as a passing family receipt. This collection distinction weakens no checker or
qualification gate.

Parent reviews all node-level symbols, shared-memory SASS, chunk/Run-Skip/shape
classes, and correlation of dump ordinals to trace launches. Write reviewed
family files as `filter`, `filter:count`, or `filter:skip:count`. Windows use
ALL one-based global launch ordinals: `skip < ordinal <= skip+count`, not just
matching kernels. Never copy 5e82392666 windows. The current family override is
global, not partition-keyed: distinct graph lists require distinct bounded
runner invocations. Full qualification needs reviewed per-KV lists covering
both graph partitions, coordinated by parent.

## 2. Authentic family precollection

After review, create each `$C/families-$kv-$graph.txt` and run:

```bash
for kv in bf16 fp8; do
  for graph in off auto; do
    bash "$COLLECT" families "$kv" "$graph" "$C/family-$kv-$graph" \
      "$C/families-$kv-$graph.txt"
  done
done
```

The helper calls the existing `stack_racecheck_union` without reuse/sidecars.
The final row MUST fail missing-proof admission; that is a collection state,
not a safety pass. Review `families.jsonl` under
`stack-sanitizer__KV__GRAPH__racecheck`: each family must have successful
process/receipt, clean race summary and successful coverage process. Retain all
native snapshots and raw dumps. No stochastic report hash is predicted.

Do not use `racecheck-full.sh` unchanged: old bundle default, missing explicit
stream/graph environment, deleted raw dumps/coverage outputs, resume on marker
or summary alone, no original command captures, systemd units, and ignored
coverage-process failure do not satisfy current provenance. Its case shape and
family syntax are references only. This helper adds no service or memory caps;
parent must review OOM risk and choose justified fresh-dump windows.

## 3. Reviewed sidecars, replay, reuse

Construct config, manifest, and family receipts exactly as specified in
`racecheck-validation/README.md`. Use actual hashes, exact config copies,
version outputs, and GPU UUID/product_architecture/driver/cuda from `gpu.xml`.
Selectors are `{}`. Review raw trace/SASS and derived inventories independently.
Family observed ordinals must match the dump and indexed per-symbol counts.
This recipe does not fabricate or automate semantic provenance.

```bash
# REPORT is an actual retained family case, NEW_REPLAY a new output path.
"$REPLAY" specialize qwen-prefill-boundary-check replay \
  --report "$REPORT" --output "$NEW_REPLAY"
# CONFIG/MANIFEST/RECEIPTS are parent-reviewed absolute paths; NEW_CHECK is new.
python3 "$E/racecheck-validation/check.py" \
  "$CONFIG" "$MANIFEST" "$RECEIPTS" "$NEW_CHECK"
```

After successful native replay/checker review, create a new reuse directory U
for each partition. Set `F=$C/family-$kv-$graph` and
`A=$F/stack-sanitizer__${kv}__${graph}__racecheck`. Copy authentic bytes for each
reviewed actual family tag T; never rewrite captured command paths:

```bash
mkdir "$U"
# Repeat the copies below for each actual passed T:
cp -a "$A/$T" "$U/out-$T"
cp "$F/stack-sanitizer__${kv}__${graph}__racecheck__${T}.log" "$U/$T.log"
cp "$F/stack-sanitizer__${kv}__${graph}__racecheck__${T}.command" "$U/$T.command"
cp "$F/stack-sanitizer__${kv}__${graph}__racecheck__${T}__coverage.command" "$U/$T.coverage.command"
cp "$A/$T.dump" "$U/$T.dump"
cp "$A/$T.coverage" "$U/$T.coverage"
printf 'reviewed original family %s; see immutable families.jsonl\n' "$T" > "$U/$T.done"
# Once per directory: exact legacy signature is two hashes with trailing spaces.
sha256sum "$B/xtask" "$B/probes.ptx" | awk '{print $1}' | tr '\n' ' ' > "$U/bundle.sha256"
```

Keep originals/snapshots at their absolute paths for native replay. Sidecars
can refer to originals; reuse copies must hash identically. Parent authenticates
model/prompt/config/tools/GPU identity, not just the legacy bundle signature.

## 4. Final queued admission using immutable precollection

Example BF16/auto; repeat serially with BF16_OFF, FP8_AUTO, FP8_OFF suffixes:

```bash
export RACECHECK_CONFIG_BF16_AUTO="$CONFIG"
export RACECHECK_MANIFEST_BF16_AUTO="$MANIFEST"
export RACECHECK_RECEIPTS_BF16_AUTO="$RECEIPTS"
export RACECHECK_REUSE_BF16_AUTO="$U"
export RACECHECK_PROFILER="$NSYS"
export RACECHECK_DISASSEMBLER=/opt/cuda/bin/nvdisasm
export RACECHECK_REPLAY="$REPLAY"
export COMPUTE_SANITIZER=/opt/cuda/bin/compute-sanitizer
unset CANDIDATE_SELECTORS
OURS_XTASK="$B/xtask" PTX="$B/probes.ptx" ARTIFACT="$MODEL" GPU_LOCK_WAIT=86400 \
  BOUNDARY_TARGET_ARITHMETIC=off RACECHECK_FAMILIES="$C/families-bf16-auto.txt" \
  ROW_IDS=stack-sanitizer/bf16/auto/racecheck EVIDENCE_ROOT="$C/final-bf16-auto" \
  bash "$E/run-qualification.sh" "$RT"
```

A bounded selection remains overall incomplete even if its stack row passes.
Full qualification needs all four sidecar/reuse suffixes, reviewed family
lists, other control/quality inputs, and observed-rejection evidence. Missing
reuse prerequisites cause fresh launches and likely mismatch frozen report
hashes: stop and review. Never generate sidecars during execution, use timing
races, or alter originals to make hashes fit.
