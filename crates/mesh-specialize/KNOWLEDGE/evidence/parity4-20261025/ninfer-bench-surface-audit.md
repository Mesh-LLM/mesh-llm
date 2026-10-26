# Pinned NInfer benchmark surface audit

The pinned tree at `/tmp/ninfer-parity-ulw.eusdSw/ninfer-pinned-interface` includes an end-to-end
engine benchmark, `bench/inference/ninfer_bench.cpp`, documented as measuring the
complete public `ninfer::Engine` route against a `.ninfer` artifact. That removes
one assumed blocker: matched **timing** does not require a new wrapper. Its
options accept only `--prompt TEXT` or `--messages FILE`, plus concurrency,
warmup, repetitions, max tokens, output format and an optional profiler range.

It does not remove the token-identity blocker. `PromptSummary` carries only
`starts_in_reasoning`, `prompt_tokens` and `has_media`, so no prompt token IDs are
exposed. `GenerationResult` does hold `generated_token_ids`, but the report emits
only `output_tokens` as a count. A text-invoked run therefore cannot prove that
NInfer and this engine consumed the same prompt IDs or produced the same output
IDs, which criterion 2 requires.

The report does expose per-run `wall_seconds`, `prefill` and `decode` execution
blocks, prompt and decode throughput, and `decode_by_batch`, so phase timing and
full-request wall are available at matched settings once the bench is built.

This audit changes the next action: criterion 2 now needs either a minimal
authorised reference adapter that exposes prompt IDs, generated IDs and phase
clocks, or an explicitly recorded limitation. No bench was built or run here,
and no timing, identity or parity claim follows from reading this source.
