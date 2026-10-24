# NInfer perplexity reference, 64d10fbf vs dev 2c94555b (c512 s256, same corpus)

| KV | Field | NInfer 64d10fbf | NInfer 2c94555b |
|---|---|---|---|
| bf16 | execution.context_tokens | 512 | 512 |
| bf16 | execution.prefill_chunk_tokens | 512 | 512 |
| bf16 | execution.score_tile_tokens | 1024 | 1024 |
| bf16 | execution.stride_tokens | 256 | 256 |
| bf16 | overall.mean_nll | 1.6205715252067148 | 1.6205715252067148 |
| bf16 | overall.perplexity | 5.055979110482228 | 5.055979110482228 |
| bf16 | overall.scored_tokens | 49148 | 49148 |
| bf16 | overall.total_nll | 79647.84932085962 | 79647.84932085962 |
| fp8 | execution.context_tokens | 512 | 512 |
| fp8 | execution.prefill_chunk_tokens | 512 | 512 |
| fp8 | execution.score_tile_tokens | 1024 | 1024 |
| fp8 | execution.stride_tokens | 256 | 256 |
| fp8 | overall.mean_nll | 1.6208592067653507 | 1.6208592067653507 |
| fp8 | overall.perplexity | 5.057433831671358 | 5.057433831671358 |
| fp8 | overall.scored_tokens | 49148 | 49148 |
| fp8 | overall.total_nll | 79661.98829410346 | 79661.98829410346 |
