# Body-only non-final prefill chunks and the prefill dispatch table

Status: Default (PREFILL_CHUNK_HEAD=skip). Token-identical; vs run: pg19-8k 8,684 vs 8,662 tok/s (+0.2%), wiki-2k neutral.

Evidence: KNOWLEDGE/evidence/wave-defaults-20261011/ (Carrack RTX 5090, OUT=256 decode/MTP4, 2 reps prefill/chunked, commit 5bb1bad95).

## Body-only chunks

`StreamForward::prefill(tokens, session) -> past` runs a forward with
`Head::Discarded`. It enqueues the token upload, embedding and every layer. It
skips the final norm, the FP8 head projection and the two greedy launches.
`MESH_SPECIALIZE_PREFILL_CHUNK_HEAD` selects the mode: `skip` (the default) or
`run`, which calls `forward` and drops the token, as before.

Callers that now use it for every chunk except the last:

- `stream_forward/chunked_bench.rs` `sequence` (timed) and `partition_check`
- `resident_model_score/stream.rs` `prefill` (decode-mode teacher scoring)

The final chunk still calls `forward`, so the selected token and logits come from
the same launches as before.

Why the tokens must stay bit-identical: the head reads only `hidden` and
`row_ids`, and it writes only arena temporaries (`head.norm`, `head.values`,
`greedy.partials`, `greedy.result`). Each forward that reads one of these
temporaries writes it first. The head writes no session state (KV, convolution
history or recurrence). `Discarded` also skips the verify export and the device
round, because both are gated on `Head::EveryRow`. The decode and verify graphs
run only for `Head::Last` with one row and for `Head::EveryRow`.

Work removed per non-final chunk: 4 launches (`embedding_norm` on one row,
`fp8_a16_head_mma`, `greedy_bf16_tiles`, `greedy_bf16_finish`). The decode
profile measured `fp8_a16_head_mma` at about 0.75 ms
(findings/stream-decode-profile-20261008.md), so about 0.8 ms per chunk is an
estimate. With 2048-row chunks, wiki-2k has at most one chunk, so nothing
changes. pg19-8k has about three non-final chunks, which is about 2.4 ms of a
prefill near 1 s (about 0.2%, inside run-to-run noise). The saving grows with
smaller chunks: 512-row chunks on 8k give 15 skipped heads, about 12 ms.

Checks the parent must run: chunked md5 wiki-2k `eb383a56` and pg19-8k
`dc620de6` unchanged; prefill `fc866aa3`/`f85b8435` unchanged (single-chunk
forwards do not reach this path). `partition_check` in the chunked bench now
covers the skip path against a one-shot forward.

## Prefill dispatch table

`stream_forward/prefill_dispatch_table.rs` lists the row thresholds in one
struct, `PrefillDispatch`. `DEFAULT` holds today's values: prefill window
9..=2048; FP8 A8 crossovers at 12 (attention), 11 (GDN) and 25 (down); NVFP4
TMA SwiGLU at 256 and linear-add at 1024; NInfer GDN at 16. Unit tests compare
each default against the admission function of its consumer.

`MESH_SPECIALIZE_PREFILL_DISPATCH` takes a `key=value` list or a file path.
`CONSUMED` is empty for now: no kernel reads the table yet, because those
schedule files belong to another worker. A non-default value for a key that is
not consumed is an error, so a tuning run cannot report a threshold it never
applied. The values are listed in `report()["prefill_dispatch"]`.

To wire a key: replace the consumer's constant with
`prefill_dispatch_table::current()?.<field>`, called at resolve time and not
per launch. Then add the key to `CONSUMED`.
