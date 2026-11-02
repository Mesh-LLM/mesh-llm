# NInfer measure/iterate notepad, 2026-10-13

Continuation of .omo/ninfer-measure-iterate-handoff-20261012.md. That file is the full context; this tracks state since.

## Done this run
- w63 recorded: e82b963da (test), 4ca735686 (docs). Finding: findings/draft-fc-window-20261012.md. Stale FC wording fixed in wide.rs, wide_project.rs, draft-q8-window and draft-prefill-wide findings.
- Repo commit hook rejects agent attribution trailers (Co-Authored-By noreply@anthropic.com). Commit without them.

## Round split from w63 raw JSON (ms per MTP4 round, BF16 KV)
| Prompt | Round | Verify | Draft | Teacher | Fold |
| --- | --- | --- | --- | --- | --- |
| pg19-512 | 18.73 | 14.69 | 2.05 | 1.88 | 0.11 |
| wiki-2k | 18.91 | 15.13 | 2.07 | 1.62 | 0.09 |
| pg19-8k | 20.08 | 15.73 | 2.13 | 2.06 | 0.15 |
NInfer fastest (FP8 KV, lm-head-draft) whole round: 16.0-16.9 ms (w56).

## w64 budget (current build 4ca735686 + doc-only, BF16 KV; NInfer = w56 / op benches)
- Rendered: scratchpad w64-budget/budget.md (budget.py --trial, NInfer op benches gap-budget-20261011 warm).
- Decode token 13.60 vs 13.02 ms: FP8 linear+add +0.40, GDN input +0.12, remainder +0.30.
- Verify 5 rows (eager): FP8 small-T +1.1 ms (includes FP8 MLP).
- Prefill FP8 A8 projections: +5.0 (512), +22.0 (2K), +91.3 ms (8K). Attention core 118.7 ms at 8K (no NInfer bench).
- NInfer draft prefill ~free: fastest vs mtp0 target_prefill 573 vs 569 ms at 8K, 140 vs 135 at 2K (w56).
- 32K MTP4 (w64 l32k): target prefill 4052, draft prefill 1271, 65 rounds x 22.46 ms (verify 17.40, draft 2.72, teacher 2.25), acc 0.731, md5 7e4bbe96, chain true. Plain 32K prefill 4041 ms, decode 61.06 tok/s.
- Full-request gap ranking: draft prefill (70/295/1270 ms at 2K/8K/32K) > target prefill (29/168/~1000) > rounds (~175-400).

## NInfer draft prefill mechanism (research, model code cited from 81c8ce0 clone at /private/tmp/skippy-gpu-research-20261009/ninfer; ops from pinned copy)
- Non-final prompt rows: stem (emb, norms, pack, Q8 FC) + K/V projections only (linear_pair Q8 [1024x5120] x2), key norm, RoPE K, kv append. No Q/gate, attention, MLP, final norm. Final row only: full block + proposal.
- Wide kernels: q8_a16_mma R64xT128 (FC, T>48), q8_pair_gemm_mma C64/C128 (K/V, >=86 cols). BF16 dequant (q*scale rounded to BF16) then mma m16n8k16 bf16. Our T5 kernels scale after MMA in FP32.
- Chunk default 1024 upstream.
- Plan: (1) KV-only wide draft prefill behind MESH_SPECIALIZE_MTP_DRAFT_PREFILL_KV (worker running), bit-identical cache via same QKV schedule; (2) port wide Q8 kernels; (3) fuse into target chunk loop.

## Landed this run (after w63)
- 934b0a96a test fix (Linux unit tests: parse_stages import, RoPE offset case).
- Teacher one-pass rows: 7472e5538 feat (switch), 9fc9bcd0f default, 0a71b7264 test (w66), 615f8275d docs. Teacher 1.88 -> 1.63 ms/round @512.
- KV-only draft prefill: 23fbe9b4d feat (switch), 1f9d819ef default, 73b72fdac launch cap 65536, 379068237 test (w68), 26d5879f9 docs. Draft prefill 305 -> 29 ms @8K, 1271 -> 113 ms @32K.
- Budget: 39264cc00 / de26fd12c.

## Verify 5-row decomposition (w64 rows5 eager vs NInfer op benches)
- GDN input 2.67 vs 2.65 ms; attn input 0.85 vs 0.79; fp8 add 1.89 vs 1.77; FP8 MLP gate/up 0.90 (NInfer sum excludes it). Verify kernels ~parity; round gap mostly draft side (4 forwards ~3.7 ms vs NInfer ~2).

## Landed since (01:00-01:50)
- e70cc741c feat t128r256 switch; e7ae9b176 default; eb674c276 test (w71); 924fe29a2 docs (+ exit-11 resolved: kernel-name filter crash in cuGraphLaunch).
- 5b4412c23 SwiGLU mxf8 switch (A/B in w73).
- 756c61def static-K FP8 linear-add decode switch (A/B in w74). SASS: 6 loads before first FFMA, rolled BRA.U, 38 regs.
- 1458facd5 device token chain switch (hardened: native_mtp_proposal_token bounds-checked kernel). w72 measured earlier version: draft 2.05->1.98 ms/round, +0.4%, identical tokens. User said do NOT shelve; re-measure in w74.
- w72 evidence + patch in KNOWLEDGE/evidence/mtp-device-tokens-20261013/ (uncommitted yet).
- Clone audit (user request, ref PR #2393): no large clones on hot path; waste = per-forward 1 MiB proposal-map validation (3 scans + memcmp), Q8 view compares, per-launch module.function lookups (~116/round), cuFuncGetAttribute per Q8 launch, ctx push/pop per call, rows==1 last_row copies, env read per forward, GDN fold ~150-190 eager calls. Worker fixing items 1/9/4/6/11; next: DraftFunctions handle cache + single ctx entry; fold graphs.

## Landed 02:00-03:15
- 258b6a597 MTP view validation once / attr cache / rows==1 / env OnceLock; 6fb796bc2 handle cache + ctx-join; e735f7023 static-K default; 7efe92ff9 device tokens default; b1418602c rustfmt.
- 5d699026f batched fold switch -> 6aa9dea43 default (w75: teacher 1.62->0.76, MTP4 183.8->195.4 @512 = NInfer matched BF16 195.3; 204.3 @2K; 144.5 @8K). 0a36a6f1d test, 9a6ee44c0 docs.
- 057c682c1 select_ordered (teacher readback no longer drains ctx/fold) -> measuring in w76 (ord vs base=w75 new binary).
- d0dee83a6 in-place chunk export; 292fdcc76 draft-path allocations; af444843b FP8 KV bind-once + batched status (needs GPU check with KV_DTYPE=fp8).
- User: subagents on Haiku from now on, review carefully (memory saved).
- Partial FP8 worker patch kept in scratchpad kv-fp8-partial (superseded by af444843b).

## Running / queued
- w69 (carrack-runs:w69-san, 00:59): build of HEAD 26d5879f9, chunkprof-32k (attribution), san.sh mtp4-pg19 + nograph x memcheck/synccheck/racecheck with REGEX native_mtp|attention_kv_append|attention_qk_prepare RACE_COUNT=64. Output $S/w69-prof32k-san-20261013, $S/w69-san-20261013.
- Worker A: t128r256 mxf8 FP8 prefill tile (MESH_SPECIALIZE_FP8_PREFILL_LARGE, default off) + map-key fix + tile-table null raw fix.
- Worker B: device-side draft token chain (MESH_SPECIALIZE_MTP_DEVICE_TOKENS, default off).
- w64-gap (Carrack tmux carrack-runs:w64-gap, launched 00:06 EDT): current-build stream profiles at 512/2K/8K (collect.sh -> $S/w64-gap-20261013) plus 32K section ($S/w64-run-20261013/l32k). Script /tmp/w64.sh, local copy in scratchpad. NInfer op benches to reuse: $S/gap-budget-20261011/ninfer/warm.
- Worker: one-pass 2..4 row teacher behind MESH_SPECIALIZE_MTP_TEACHER_ROWS=serial|batched (default serial). Host-side only; Q8 kernels already mask partial windows.

## Next
1. Render budget from w64 (budget.py --trial with ninfer/ from gap-budget-20261011); add 32K attribution.
2. Build + A/B teacher batched vs serial (MTP4 pg19-512/wiki-2k/pg19-8k), compare teacher phase ms, tokens, acceptance.
3. Then the largest remaining row from the budget.

## Mirror note
Remote crate root on Carrack has stray trial files (end-time.txt, units-*.txt, process-*.csv...). Not ours to delete; ignore in hash diffs.
