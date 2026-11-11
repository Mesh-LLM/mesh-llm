# N3 raw assembly (2026-11-08)

Exact `technique-raw-assemble` commands for the four checks that the
development-only N3 adapter unblocked. The adapter uses NInfer internals
(`ninfer-adapter/ninfer_parity_adapter_n3.inc`) and must be removed before ship.
The GPU smoke was `ninfer-adapter-n3-smoke-galaxy-20261108-v1` on Carrack:
`fairness.json`, `drain-wait.json`, `drain-abandon.json`, `lifetime.json`,
`retire-retire.json` and `retire-control.json`, all rc0.

These commands only add sidecars and derives. One raw report per side and row
goes to `technique-oracle-gen`. If a row has other checks, add their sidecars
and derives to the same command. Every sidecar name and derive name must stay
unique within a row.

Placeholders:

```bash
X="cargo run -q -p xtask -- specialize"   # or the built xtask binary
N3=<root>           # N3 adapter outputs (fairness.json, drain-wait.json, lifetime.json, retire-*.json)
NI=<ninfer primary> # the row's NInfer primary (adapter --sequence report, or the C2 adapter report for context-cache-ownership)
OURS_SEQ=<ours qwen-request-sequence report>              # for prefix-reuse, run with "in_flight_retirement": true
OURS_C2=<ours C2 raw.json>                                # context-cache-ownership ours primary
OURS_DRAIN=<qualification out>/failure__<kv>__<graph>__drain/case-0000.json
```

Run the adapter flags shown below together with the usual run flags (`--artifact`,
`--tokens`, `--device`, `--max-context`, `--prefill-chunk`, `--kv`, `--speculation 0`,
`--proposal-head full`, `--temperature 0`, `--seed`, `--stop none`, `--warmup 1`,
`--repetitions 1`, `--warmup-output-tokens`).

## scheduler-executor / fairness and drain

NInfer producers:

```bash
ninfer_parity_adapter <run flags> --output-tokens 8 --allow-prefix-reuse false \
  --sequence $N3/seq.json --max-concurrency 2 --observe-prefill-schedule true --output $N3/fairness.json
ninfer_parity_adapter <run flags> --output-tokens 256 --allow-prefix-reuse false \
  --drain-probe wait --output $N3/drain-wait.json
```

Fail-closed preconditions. Stop if any line prints `false`:

```bash
jq -e '.completed and .exit_code == 0 and .options.max_concurrency == 2 and .n2.concurrent_sequence
       and .n3.flags.observe_prefill_schedule and (.n3.prefill_schedule[0].sequence_ids | length) == 2' $N3/fairness.json
jq -e '.completed and .exit_code == 0 and .n3.drain_probe.mode == "wait"
       and .n3.drain_probe.at_engine_destroy.running_requests >= 1' $N3/drain-wait.json
```

```bash
$X technique-raw-assemble --primary $NI \
  --sidecar fairness=$N3/fairness.json \
  --sidecar drain=$N3/drain-wait.json \
  --derive 'drained=bool(/sidecars/drain/n3/drain_probe/drained)' \
  --output ninfer-scheduler-executor-raw.json

$X technique-raw-assemble --primary $OURS_SEQ \
  --derive 'drained=bool(/controls/drain_closed)' \
  --output ours-scheduler-executor-raw.json
```

Case pointers:

- fairness: ours `/fairness/prefill_rotation` (qwen-request-sequence embeds the
  boundary scheduler witness at `/fairness`); NInfer
  `/sidecars/fairness/n3/prefill_schedule/0/prefill_rotation`. Expected
  `[0,1,0,1,0,1]`. There is no `/derived/prefill_rotation`, because the grammar has
  no array-valued function and the owner indices are already numeric.
- drain case 1: `/derived/drained` on both sides, expected `[1]`. The planned
  `drained && exit_code == 0` is split: `exit_code == 0` is a precondition above,
  because the grammar has no conjunction.
- drain case 2: ours `/controls/charged_after_drain`, NInfer
  `/sidecars/drain/n3/drain_probe/charged_after_drain`, expected `[0]`.

Scope (user decision 2026-11-08, "C3 drain: Accept equivalence"): NInfer's drain is
deferred until the last handle is released. The witness is the dev-only
`--drain-probe`. `drain-abandon.json` may be added as
`--sidecar drain_abandon=$N3/drain-abandon.json` for information only.

## context-cache-ownership / lifetime

NInfer producer:

```bash
ninfer_parity_adapter <run flags> --output-tokens 32 --allow-prefix-reuse false --snapshots true \
  --lifetime-probe true --output $N3/lifetime.json
printf 'false\n' > $N3/false.json
```

Fail-closed preconditions:

```bash
jq -e '.completed and .exit_code == 0 and .snapshots[3].label == "final"
       and .n3.lifetime_probe.cuda_ledger.interposed' $N3/lifetime.json
jq -e '. == false' $N3/false.json                    # the literal must be false
jq -e '.passed == true and .schema == "lifetime-receipt-v1" and .checkpoints.held == true
       and (.post_drop.exercised | index("context") and index("buffer"))' $OURS_LIFETIME
```

Ours producer (one cell per admitted combination: bf16 stream, bf16 graph, fp8 stream; FP8 KV has no graph variant):

```bash
env MESH_SPECIALIZE_KV_DTYPE=<kv> MESH_SPECIALIZE_EXECUTION=<stream|graph> MESH_SPECIALIZE_BENCH_TIMING=raw-ids-v2 \
    MESH_SPECIALIZE_LIFETIME_RECEIPT=$OURS_LIFETIME \
    $X specialize qwen-model-bench --artifact $ART --tokens @pg19-512.txt --output-tokens 16 --repetitions 1 \
    --ptx $PTX --device 0 --output $OURS_C2 --capacity 40960
```

```bash
$X technique-raw-assemble --primary $NI \
  --sidecar lifetime=$N3/lifetime.json \
  --sidecar false_literal=$N3/false.json \
  --derive 'live_state_objects=num(/sidecars/lifetime/snapshots/3/runtime/state_objects)' \
  --derive 'teardown_unreleased=eq(/sidecars/lifetime/n3/lifetime_probe/teardown_released,/sidecars/false_literal)' \
  --output ninfer-context-cache-ownership-raw.json

$X technique-raw-assemble --primary $OURS_C2 \
  --sidecar lifetime=$OURS_LIFETIME \
  --sidecar false_literal=$N3/false.json \
  --derive 'live_state_objects=num(/sidecars/lifetime/live_total)' \
  --derive 'retained_state_owner=eq(/sidecars/lifetime/owner_expired,/sidecars/false_literal)' \
  --output ours-context-cache-ownership-raw.json
```

The planned `live_state_objects = final state_objects + (1 - teardown_released)` needs
a sum, so it is split into two cases. Case 1 is `/derived/live_state_objects` on both
sides, expected `[0]`. Case 2 is ours `/derived/retained_state_owner` against NInfer
`/derived/teardown_unreleased`, expected `[0]`. `eq(teardown_released, false)` is
`1 - teardown_released` for a boolean. The adapter's `teardown_released` already
requires that all nine `after_teardown` CUDA ledger counters are 0, that
`untracked_releases` is 0, that `non_vacuous` holds, and that the weak `Engine::impl_`
owner expired with use_count 1.

## prefix-reuse / in-flight-retirement

NInfer producers. `seq.json` is `{"prompts":[P, K]}`, where P is the shared prefix
and K is an unrelated blocker:

```bash
for m in retire control; do
  ninfer_parity_adapter <run flags> --output-tokens 32 --allow-prefix-reuse true \
    --sequence $N3/seq.json --retire-prefix-probe $m --output $N3/retire-$m.json
done
```

Fail-closed preconditions:

```bash
jq -e '.completed and .exit_code == 0 and (.n3.retire_prefix_probe as $p | $p.mode == "retire"
       and $p.erase.window == "waiting" and $p.erase.attempted and $p.erase.returned
       and $p.waiter.revocations_before == 0 and $p.waiter.revocations_after == 1 and ($p.waiter.retained_after | not)
       and $p.result.admission.fallback_reason == "SourceRevoked")' $N3/retire-retire.json
jq -e '.completed and .exit_code == 0 and (.n3.retire_prefix_probe as $p | $p.mode == "control"
       and $p.erase.window == "waiting" and ($p.erase.attempted | not) and $p.result.reused_prompt_tokens > 0)' $N3/retire-control.json
jq -e '.in_flight_retirement.both_restored and .in_flight_retirement.entry_retired_while_pending' $OURS_SEQ
```

```bash
$X technique-raw-assemble --primary $NI \
  --sidecar retire=$N3/retire-retire.json \
  --sidecar retire_control=$N3/retire-control.json \
  --derive 'retirement_mismatches=count_ne(/sidecars/retire/n3/retire_prefix_probe/result/generated_token_ids,/sidecars/retire_control/n3/retire_prefix_probe/result/generated_token_ids)' \
  --output ninfer-prefix-reuse-raw.json

$X technique-raw-assemble --primary $OURS_SEQ \
  --derive 'retirement_mismatches=num(/in_flight_retirement/retirement_mismatches)' \
  --output ours-prefix-reuse-raw.json
```

Case: `/derived/retirement_mismatches` on both sides, expected `[0]`. `count_ne`
fails if the two ID arrays differ in length. In the smoke, the 32 waiter IDs were
identical. `erase.window == "missed"` means the check is incomplete, not a pass.
The sidecar is named `retire_control` because `/sidecars/control` is already the
eviction control in this row.
