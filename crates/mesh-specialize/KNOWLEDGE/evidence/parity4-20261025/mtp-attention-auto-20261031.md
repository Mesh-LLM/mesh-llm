# MTP draft attention: unset selector is `auto`, 2026-10-31

Base `a8f0018ee2`. `MESH_SPECIALIZE_MTP_ATTENTION` (BF16 grouped MMA draft partial plus natural
merge, CHANGED, draft-only) was opt-in. A plain default-on would reproduce the 2026-10-30
verify-attention FP8 regression class (`verify-attention-mma-fp8-auto-20261030.md`) wherever the
draft attention is eligible but its V storage is not BF16, because the candidate `ensure!`s
"MTP attention candidate requires BF16 V storage". Same pattern as the fix in 17d4fcc102.

Selector (`kernels/mtp_ops.rs`): unset parses to `Mode::Auto`; `on` and `off` are unchanged.
`attention_selected(mode, eligible, bf16_v)`: `off` never selects; `auto` selects exactly when
eligible (native MTP, rows <= 5) and the session resolves the BF16 reader; `on` keeps the strict
error. Both call sites (eager `resident_attention_split.rs`, captured
`native_draft_graph/attention.rs`) use it. `execution.stream_forward.mtp_attention` reports
`selected` (`auto`/`on`/`off`) plus process `applied`/`existing` preparation counts.

FP8 target KV: the draft cache defaults to FP8 (`mtp_draft_fp8_kv.rs` `from_env`, default on with
FP8 KV and split-decode). Its layout has `mtp.attention.k_scale`, so eager attention returns into
`resident_attention_draft_fp8::run` (`resident_attention_core.rs:68`) and the graph returns into
`core_fp8` (`native_draft_graph/attention.rs:219-220`) before the selector is read. With
`MESH_SPECIALIZE_MTP_DRAFT_FP8_KV=off` the draft cache is BF16, the reader resolves, and the
candidate is valid there too.

Speed evidence (not re-run): 7 alternating BF16 pairs at a HEAD-equivalent bundle,
`/data/parity4-evidence-20261025/mtpatt-20261031`: decode 17.014 -> 16.845 ms/round (paired ratio
median 0.9901, range 0.9900-0.9912), draft -0.130 ms/round, IDs/rounds/acceptance identical in
all 7 pairs, both arms deterministic. NLL scoring runs only the target.

Host gates (Carrack, nightly-2026-09-25): fmt check, 1856 lib tests (1 ignored), clippy
`-D warnings` on mesh-specialize and xtask, release xtask and PTX bundle `RT/helper-mtpatt-auto-gates`.
GPU qualification (sanitizers with auto, FP8 unset == off, BF16 unset applies the candidate) is
queued as `.omo/notes/mtpatt-auto-run.sh` and NOT RUN here.
