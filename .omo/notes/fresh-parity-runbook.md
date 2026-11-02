# Fresh C2 preparation, not a completed matrix

The wrapper calls existing `parity-plan.sh gen/check`. It performs no GPU, Cargo, service, or xtask invocation. Default mode requires real nonempty current-source quality input. Explicit `PARITY_COLLECTION_ONLY=1` accepts only one empty JSON array in a real `QUALITY_SRC` file. Neither preparation mode establishes parity.

## Fixed scope

Carrack workspace (`RT`): `/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`. Supplied bundle: `$RT/attention-bundle-d712954489`, revision `d7129544895bf001b2882e4f929a379fc3e58433`. Attention opt-ins default OFF; the standard lengths don't exercise new9..11. Don't enable candidates for this matrix.

Profiles are `bf16-off`, `bf16-mtp1`, `bf16-mtp4`, `fp8-off`, `fp8-mtp1`, `fp8-mtp4`, and `fastest`, each at 106/512/2048/8192/32767 inputs: 35 cells, seven alternating pairs, 490 serial producers. Capacity 40960, configured chunk ceiling 2048, outputs 256, concurrency 1. Planner order is pair-major with adjacent two-engine pairs; ours runs first on even pairs, NInfer on odd pairs. Adapter concurrency is explicitly 1. The `final-engine-parity` claim and all manifest/build checks remain unchanged in collection mode.

## Concrete inputs required from the parent

Export these variables; the wrapper supplies no runtime-path defaults.

| Variable | Required input |
|---|---|
| `BUNDLE` | Supplied bundle above, with verified `SOURCE_REVISION` and `SHA256SUMS`. |
| `TREE` | Actual frozen source directory that built it; inspect archive/build receipts, don't guess its location. |
| `ADAPTER_DIR` | Verified directory with `ninfer_parity_adapter` and generated `SHA256SUMS`. `$RT/final-ninfer-adapter` is historical context, not current proof. |
| `NINFER_SOURCE_ROOT` | Actual clean checkout at `2c94555b8a74c3feff25df8a50b767c22961e559`. |
| `NINFER_ENGINE_LIB` | Actual linked `libninfer_engine.a`, established from adapter `link.libs`. |
| `NINFER_LIB` | Actual colon-separated absolute library directories for `--library-path`. |
| `ARTIFACT` | Actual pinned Qwen artifact; hash its bytes. |
| `MANIFEST_SRC` | Fully rebound manifest: prompts, identities, head domains, required quality keys, and justified fastest selection. |
| `QUALITY_SRC` | Default: real nonempty current-source quality rows. Collection-only: exactly one empty JSON array, no partial rows. |
| `PLAN` | Inspected deployed copy of `.omo/notes/parity-plan.sh`. |
| `RUN_PARITY` | Inspected deployed copy of `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-parity.sh`. |
| `JOB_TMP` | Absolute unused scratch path separate from the evidence root. |

Create a new empty absolute evidence directory as `ROOT`, not the old `/data/parity4-evidence-20261025/final-parity-5e82392666`. Verify live GPU UUID, CUDA driver integer, tokenizer digest, device peak-memory evidence, artifact proposal row domain, and bundle/archive linkage. Hash comparisons cannot establish those live facts. MTP1/MTP4 and fastest use matched optimized proposal heads; ordinary uses full heads. Fastest must use depth 1 or 4, but inherited FP8/MTP4 isn't evidence of fastest selection.

## Existing freeze interfaces

`attention-sliced-build.sh ROOT FULL_REV` and `ninfer-adapter/build-adapter.sh` already generate runtime/adapter receipts. Reuse them without rebuilding here. `.omo/notes/final-parity-gen.sh` documents manifest field rebinding: sorted Rust listings under `crates/mesh-specialize/{src,reference}` and `tools/xtask/src` for ours source hash, `git archive HEAD | sha256sum` for NInfer, linked static library for NInfer `ptx_sha256`.

Don't execute that generator unchanged: it hardcodes historical quality paths and staging/default paths. Supply a manifest rebound with its existing field mapping, genuine source linkage, and verified model/tokenizer/device facts. The wrapper verifies bindings and explicitly overrides all planner runtime inputs before:

```bash
bash "$PLAN" gen "$ROOT"
bash "$PLAN" check "$ROOT"
```

It archives the exact `QUALITY_SRC` bytes as `quality.json` and checks byte equality. Collection mode also writes `quality-pending.json`, a preparation receipt with the archived quality digest and explicit false completion/identity fields. This isn't a quality row or provenance claim. `INPUTS.sha256` covers all frozen inputs and that receipt. A failed preparation may leave a partial directory; inspect it, then choose another empty root.

## Collection-only lifecycle

Default invocation:

```bash
bash .omo/notes/fresh-parity-preflight.sh "$ROOT"
```

Explicit collection preparation, with a real empty-array file already supplied as `QUALITY_SRC`:

```bash
PARITY_COLLECTION_ONLY=1 bash .omo/notes/fresh-parity-preflight.sh "$ROOT"
```

`execute.rs::execute()` archives quality, admits the plan, launches and checks all 490 jobs serially, collects `samples.json`, then validates. Missing quality therefore needn't prevent receipt collection. With all receipts valid and other gates passing, the collection run's final nonzero exit and `INCOMPLETE` verdict are expected. Failures, missing receipts, or other gate problems remain real failures, not successful collection. Retain all archived inputs, samples, attempts, and producer receipts. Never fabricate rows, overwrite archived `[]`, or relabel old quality source hashes.

Only a later final gate using genuine complete current-source quality can complete C2's parity gate:

```bash
"$BUNDLE/xtask" specialize parity-gate --manifest "$ROOT/parity-run/manifest.json" \
  --samples "$ROOT/parity-run/samples.json" --quality "$QUALITY_COMPLETE" --output "$FINAL_GATE"
```

The parent supplies real `QUALITY_COMPLETE` and unused `FINAL_GATE` paths. This doesn't retroactively change the original archived run verdict. Quality provenance, source joins, all gate requirements, and the identity objective below still need proof.

## Token identity remains outstanding

The prepared manifest uses `speculative_identity: "quality"` with canonical target OFF. Quality mode joins ordinary targets by build/prompt/KV/pair and records divergence, but **does not certify speculative token-ID identity**. The original requested token-ID identity objective remains outstanding. Don't reinterpret it as quality-only or claim this collection plan satisfies it. NInfer speculative IDs can differ from ordinary IDs; preserve actual vectors and comparisons for the parent's identity adjudication. No NLL, determinism, degeneration, task, or sanitizer requirement is waived.

Requests use raw token IDs, no server/chat-template transformation, `raw-ids-no-transform`, no prefix reuse, fixed outputs ignoring EOS, and synchronous public-call return. Exact known producer flags, in order:

```text
specialize parity-bench-ours --manifest FILE --profile PROFILE --input-tokens N --pair N --pair-position N --artifact ABS --ptx ABS --output NEW_DIRECTORY
specialize parity-bench-ninfer --manifest FILE --profile PROFILE --input-tokens N --pair N --pair-position N --artifact ABS --adapter ABS --library-path ABS --output NEW_DIRECTORY
```

Planner env explicitly sets stream execution, rows 2048, `raw-ids-v2`, speculation `off/mtp1/mtp4`, KV, auto graphs, and canonical target OFF. Children clear inherited env. NInfer receives max context 40960, chunk 2048, matched head, 256 outputs, depth+2 warmup outputs, temperature 0, seed 1, no reuse, stop none, one warmup/repetition. Verify frozen adapter explicit minimum-capacity behavior.

## Parent launch and local checks

Verify frozen-tool manifest/plan admission and live prerequisites before launching. Default also requires full quality coverage/provenance; collection mode deliberately records it pending. The bundle predates evidence-only replay/checker changes: don't silently replace it. Existing `final-parity-precheck.sh` expects a deployed sibling named `final-parity-plan.sh`; inspect deployment before reuse.

The wrapper prints the quoted existing launch:

```bash
OURS_XTASK="$BUNDLE/xtask" NINFER_XTASK="$BUNDLE/xtask" PTX="$BUNDLE/probes.ptx" \
EXPECTED_NINFER_HEAD=2c94555b8a74c3feff25df8a50b767c22961e559 \
NINFER_SOURCE_ROOT="$NINFER_SOURCE_ROOT" bash "$RUN_PARITY" "$ROOT"
```

The parent coordinates its single GPU launch. Runner holds the GPU0 lock, checks comfyui-mcp is off, changes no services, and rejects existing run outputs.

Local quality-admission fixtures run no planner/collector/GPU:

```bash
bash -n .omo/notes/fresh-parity-preflight.sh
shellcheck .omo/notes/fresh-parity-preflight.sh
bash .omo/notes/fresh-parity-preflight.sh --check-quality-fixtures
```

They check default rejection of `[]`, explicit acceptance with byte-preserving archival and pending receipt, and rejection of partial rows, objects, and multiple JSON values. They don't validate real remote inputs.

Local history says the old 5e82392666 matrix stopped after pass 1 for prefill regressions; remote artifacts weren't inspected here. This recipe changes runtime bindings and output root, not thresholds, profiles, capacity, token semantics, or the unresolved identity requirement. No completed fresh matrix is claimed.
