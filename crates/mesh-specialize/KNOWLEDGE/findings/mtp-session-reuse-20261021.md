# Native MTP session reuse, 2026-10-21

`MESH_SPECIALIZE_MTP_SESSION_REUSE=off|on` is process-fixed and defaults to
`off`. Empty, unknown, and non-Unicode values fail. `on` retains the successful
warmup's target/draft state allocations, prompt-hidden export, and token-chain
storage per benchmark Speculator. It also warms M=1 and all verify tail sizes
before measured repetitions. The off arm keeps fresh-session execution.

## Source budget

This is source attribution, not a measurement of the individual 125 ms costs.
`resident_model_bench/speculation.rs::run` times the entire `decode` call.
`decode::prefill` creates target state before its target-prefill timer, and
`decode::speculate` creates draft state before its draft-prefill timer.
Both arenas call `ResidentState::initialize_zero`: a 1 MiB host zero vector,
then synchronous `cuMemcpyHtoD_v2` uploads over the entire allocation. There
is no device memset here. Allocation may hit the device pool, but zero uploads
still happen on every request. Buffers above the 64 MiB pool cap also incur
driver allocation/free, and `cuMemFree` can synchronize.

Let C be context capacity and P prompt rows. Qwen has 48 GDN and 16 attention
layers. Target BF16 payload is `153,944,064 + 65,536*C` bytes. The recurrent
portion is 48 times 3,145,728 bytes; convolution history is 48 times 61,440.
FP8 target payload is `153,944,064 + 33,536*C`, including scales/status.
Draft BF16 K/V is `4,096*C`. Layout alignment can add padding for odd capacities.
At C=40960 these payloads are respectively 2,838,298,624, 1,527,578,624,
and 167,772,160 bytes. Prompt-hidden export is `P*5120*2` bytes, or
5/20/80/320 MiB at 512/2K/8K/32K. The chain is depth times 32 bytes.

Graph executables already belong to StreamForward. Fresh target addresses
force capture plus update/re-instantiation for M=1 and each verify row-count
key. Stable retained state address, byte extent, capacity, arena, record/export,
weights, module, and ingress addresses satisfy their existing Binding checks.
The reuse warmups cover every row-count tail. No draft graph exists here.
No kernel changes or new graph-capture mechanism are introduced.

Target prefill and hidden export still run for every prompt. Draft shifted-prompt
prefill also still runs, including its transient normalization/copy/forward
buffers, selections and completion boundaries. Its historical real-work costs
are about 7.9/29/113 ms at 2K/8K/32K. They are not removable allocation overhead.
Initial context synchronization, draft-prefill completion, round completion,
and final context synchronization remain. The candidate removes repeated arena
allocation/free, full KV zero upload, prompt-export allocation/free, and graph
rebinding, not those waits or prompt computations. Plain sequence wall previously
excluded session construction; its native-request diagnostic includes it.

## Reset argument and qualification

Only completed requests publish reusable owners. Pending guards still drain
both native streams on errors/unwind; failed requests are not cached. A new
unpoisoned cursor has past=0 and the same capacity. The target's 96 GDN regions
are zeroed, 153,944,064 bytes total. Draft state is KV-only. Old target/draft KV
and FP8 scale/status rows are invisible at past=0 and each append writes the
prefix before attention reads it. Prompt-hidden rows are fully overwritten.
GDN record/export scratch is overwritten by each verify before fold/teacher.
Pending token, totals, rounds, stop state and cache readiness are request-local.
The retained token chain must have an empty, valid produced prefix; every used
record/ID/flag is written before read, while unused slots/reserved bytes are
ignored. Existing terminal-seed validation consumes an unused device seed.

The report exposes `stream_forward.mtp_session_reuse` with `env`, `selected`,
and cumulative `reused_requests`, including extra graph warmups. Three MTP4
measured repetitions should yield 7 reused requests, with zero for off.
Arithmetic class is EXACT. Expect identical IDs per repetition, cursors and
acceptance counters. Expected sequence-wall reduction is the removable fraction
of the observed approximately 125 ms, plausibly near 100 ms at short prompts;
153.9 MB recurrence reset and all draft prefill remain. No measured gain is claimed.

Carrack plan, using immutable matching binary/PTX/artifact and comma-ID files:

```bash
for cell in pg19-512 pg19-8k; do
  for reuse in off on; do
    MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_SPECULATION=mtp4 \
    MESH_SPECIALIZE_MTP_SESSION_REUSE=$reuse \
    "$XTASK" specialize qwen-model-bench --artifact "$ARTIFACT" \
      --tokens "@$TOKENS/$cell.ids" --output-tokens 256 --repetitions 3 \
      --ptx "$PTX" --device 0 --output "$OUT/$cell-$reuse.json" --capacity 40960
  done
done
```

The parent must bind XTASK/ARTIFACT/PTX/TOKENS/OUT to its sealed Carrack inputs.
Compare every generated ID, final cursor, acceptance counter and dispatch report,
then compare sequence_wall_seconds rather than moving draft prefill between
timers. Repeat with graph selectors off, device tokens off, teacher seed on,
EOS stops, and unfiltered memcheck/synccheck/racecheck before qualification.
There is no new operator or PTX, so no new operator-check or PTX build is needed.
GPU execution, tokens, sanitizers, latency, and peak memory are NOTRUN locally.
NInfer d44 startup references are program_impl.cpp:38-89 and serve/main.cpp:63-90.
