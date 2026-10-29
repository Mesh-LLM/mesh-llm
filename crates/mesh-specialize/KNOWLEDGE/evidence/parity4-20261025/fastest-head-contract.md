# Fastest-profile proposal head contract

The final task requires matched optimized proposal heads for the fastest
profile. The gate previously let that profile select depth zero with a full
target head, because it accepted every supported depth and then derived the
head label from that depth. Such a cell could satisfy the generic profile
rules while measuring a different requested configuration.

Fastest now requires depth one or four. Both remain valid when the existing
optimized-head domain, KV, sampling, and timing checks pass. The focused
regression rejects a depth-zero/full-head fastest profile while admitting both
supported speculative depths. Ordinary profiles keep their full target head.

All 44 parity-contract tests, xtask check, and warning-denying Clippy pass
locally and natively. This corrects manifest admission only; it supplies no
reference adapter, measured fastest selection, or performance result.

## Proposal-head domain equivalence, 2026-10-29

Both engines use the same row domain for the optimized proposal head. The
evidence is the following chain of runtime bindings and pinned source:

1. Same artifact bytes. Final parity manifests require every build's
   `model_sha256` to equal the pinned Qwen artifact hash
   (`validate.rs`, `Claim::FinalEngineParity`), and the NInfer importer
   rejects any report whose prompt IDs, KV, depth, `proposal_head`,
   outputs, warmup, prefix reuse, stop or context differ from the cell
   (`ninfer.rs::check_report`).
2. NInfer domain. At 2c94555b, `bind_proposal`
   (`src/models/qwen3_5/load/text.cpp:118-140`) binds artifact tensor
   `proposal/token_ids` (INT32, `rows` entries, unique and inside the public
   domain) whenever the artifact proposal is indexed. With
   `ProposalHead::Optimized`, `execution/mtp.cpp:290-305` takes the argmax
   over those `rows` logits and remaps each winner through `token_ids`.
3. Our domain. `model_benchmark/identity.rs` reads the same artifact object
   through `native_mtp_views().proposal_tokens` at run time, reports 131072
   rows, and hashes them row-ordered as little-endian u32
   (`head_domain_sha256` c348bf8d...ad756c). `raw.rs` requires that hash to
   equal the cell's resolved `head_domain_sha256`.

The NInfer adapter cannot emit its own domain hash: the public `Engine`
API does not expose `ProposalWeights::global_token_ids`. Equivalence
therefore rests on (1)+(2)+(3), not on a NInfer-side runtime hash. A
NInfer-side hash would need a non-public accessor and is not added.
