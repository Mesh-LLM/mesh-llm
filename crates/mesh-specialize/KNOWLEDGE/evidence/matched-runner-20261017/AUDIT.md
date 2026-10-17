# Matched runner audit

Baseline: mesh HEAD `44ac6e84b`, branch `codex/issue-1393-feasibility`.
Read-only Carrack inspection: 2026-10-16. Directory date is the requested label.
NInfer HEAD `d44ab58408aa389728cd8b1ee50179527e1f3e0d`.
No GPU execution or service changes occurred during this audit.
Paths beginning `old/` mean `../matched-runner-20261011/`; `NInfer/` means
`/home/ndizazzo/dev/oss/ninfer/` on Carrack. Rust paths are repo-relative.

## Findings

1. **FIXED: GPU lock and service lifecycle.** `old/run-matched.sh:54-106`
   delegates isolation without taking the shared lock. `old/w77.sh:128-149`
   demonstrates locking and initially-active USER service handling. New
   `run-matched.sh:43-46` takes fd 9 with a 7200-second wait before manifest,
   collection, report, and cleanup. `lifecycle.sh:7-70` snapshots both units,
   stops only active units, refuses unrelated GPU0 users, restores in EXIT,
   polls port 1235 for HTTP 200, and writes `cleanup.json`. Cleanup failure
   exits 99; otherwise the run/gate code survives. Explicit `return 0` avoids
   a final false `cmd && return N` under errexit. Owned timed work uses a
   process group so signal cleanup does not restore services over that work.
   SIGKILL/power loss cannot run a shell EXIT trap.

2. **FIXED: semantic exit propagation.** `old/stats.py:414-425` returns zero
   even for FAIL; `old/run-matched.sh:226-230` uses that status. New
   `report.sh:7-18` reports, then invokes copied `report_gate.py:30-48` with
   required pairs from REPS. It writes `gate.json` and returns the gate code.
   Report parse failure writes a failure receipt instead of using stale output.
   Copied gate accepts parity, rejects FAIL/incomplete/duplicates/extra reps.
   This is a statistical gate, not quality, identity, or memory certification.

3. **DOCUMENTED-LIMIT: server prompt IDs unavailable.** `old/stats.py:295-296`
   checks only counts. NInfer `src/serve/http_server.cpp:434-475` registers chat,
   responses, and count routes, not `/tokenize`. Its
   `src/serve/openai_responses_response.cpp:217-218` returns only input count.
   `src/serve/request_log.cpp:552-580` logs counts/timings, not prompt IDs/text.
   `src/serve/openai_chat_request.cpp:115-130` rejects requested logprobs.
   CLI `apps/cli/main.cpp:307-311` prints generated IDs, not prompt IDs;
   `apps/perplexity/main.cpp:234-236` internally tokenizes but is not an ID-dump
   interface. `ninfer --help` confirms no tokenizer-only mode. No such GPU CLI
   was run. New `prompt_contract.py:31-96` rejects derived inputs, checks our
   exact prompt/warmup IDs, checks the actual archived NInfer `request_body`,
   and hashes single-turn no-thinking rendered text. The template file is pinned
   to the prompt provenance and supplied explicitly to NInfer. Counts plus
   text SHA are a fallback, not proof of the server's encoded IDs. A server
   prompt-ID export remains required for an exact identity claim.

4. **FIXED: process freshness.** `old/run-matched.sh:171-204` reuses one server
   over five inputs. New `run_ninfer_one` starts a fresh server for every
   config/input/rep, as ours does. Process startup is outside timed request
   metrics. This costs 245 server starts for the default 35 cells x 7 reps;
   actual startup cost is not measured. AB/BA and reversed config ordering
   remain. Each side uses the same input order; no cross-input cache survives.

5. **FIXED + DOCUMENTED-LIMIT: full-prompt warmup policy.**
   `old/stats.py:132` copies an unrelated warmup. New
   `prompt_contract.py:44-67` uses the exact measured body with max_tokens
   2 plain, 3 MTP1, 6 MTP4, matching
   `crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs:392-425`
   and `resident_model_bench/speculation.rs:97-106`. `fastest` requires MTP4
   on ours. Collectors check warmup prompt/output evidence. NInfer's mandatory
   `src/serve/generation_service.cpp:457-472` hi/4 startup request cannot be
   disabled by its CLI; `apps/serve/main.cpp:68-79` runs it before listening.
   Graph capture/rebind behavior and internal startup warmup remain different.
   Do not claim identical total warmup work.

6. **FIXED + DOCUMENTED-LIMIT: output length.**
   `old/stats.py:297-298` already rejects completion counts other than 256;
   the new collector retains that check and validates resolved zero penalties
   and temperature. `ninfer-serve --help` exposes `--default-max-tokens`,
   `--greedy`, `--no-thinking`, but no `ignore_eos`/`min_tokens`. Source search
   across `src/serve` found no such controls. Default EOS tokens come from
   `src/models/qwen3_5/frontend/tokenizer.cpp:342-362,834`. Short completions
   invalidate the cell, never rescale or retry selectively. The benchmark
   cannot force exact output length on this server; incomplete matrices fail.

7. **DOCUMENTED-LIMIT: timing definitions retained, not aligned.**
   `old/stats.py:168-175,252-258` aliases ours TTFT to prefill and charges draft
   prefill to MTP `decode_tok_s`; NInfer decode excludes draft prefill and logs
   engine TTFT/decode/total. `fastest` maps ours BF16 MTP4 to NInfer FP8 MTP4 +
   `--lm-head-draft`, not a matched-KV or proven-optimal comparison.
   `crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs:438-447,518-520`
   allocates the plain session before sequence timing.
   `resident_model_bench/speculation.rs:112-114,145-161` starts MTP sequence
   before allocation; no separate allocation duration exists to reconcile it.
   NInfer `src/serve/request_log.cpp:573-576` includes prepare in total/TTFT.
   New `stats.py` preserves all four gate names and formulas, labels the
   report and samples, and points to this limit. Do not use these values as
   an aligned end-to-end comparison or claim full item-26 qualification.

8. **FIXED + DOCUMENTED-LIMIT: artifact binding.**
   `old/manifest.sh:67-79` already records binary/PTX/model SHA; prompts are
   only in a separate hash file at `old/run-matched.sh:46`. New
   `artifact_binding.py:20-76` adds prompts, plan, template, all executables,
   optional expected-hash checks, frozen copies, and end-of-run rehashing.
   The manifest pins model SHA and NInfer HEAD as before. The ours report's
   PTX hash must match. Carrack NInfer is dirty (`src/serve/serve_options.h`
   modified; untracked `.omo/`, `tools/convert/qwen3_8_27b/`). Source HEAD is
   not proof of binary correspondence; binary SHA is the actual run identity.
   In-place concurrent mutation between endpoint hashes is not prevented.

9. **FIXED: README claims.** `old/README.md:85-98` describes outdated bench
   paths and allocation boundaries. New README describes current all-length
   model-bench, plain allocation exclusion, MTP inclusion, and
   `tools/xtask/src/specialize/model_bench.rs:80-85`: harness elapsed surrounds
   model_benchmark::run, including loading/JIT/warmup. It is not request time.

## Open qualification

The actual GPU matrix contains 490 samples. With the `request_body` validator
corrected, replay against unchanged original receipts recovered 490 valid samples
across 35 cells with seven pairs each. The unchanged gate is FAIL with
`complete=true`, one PASS cell and 34 FAIL cells. Service restoration and HTTP 200
health were verified. See the [reanalysis evidence](../item26-reanalysis-20261017/).

**OPEN:** startup cost, independent server token-ID proof, aligned metric
definitions and request/TTFT instrumentation, identical total warmup work,
long-window quality, and final peak-memory gates. The recovered diagnostic
matrix does not certify these qualification requirements. This directory is the
knowledge entry for this runner change; no runtime defaults or parent knowledge
indexes were changed.

## Item26-b validator correction and raw replay, 2026-10-17

Finding 3's intended request binding read the wrong schema key. Baseline trial
receipts store the submitted body at top-level `request_body`, not `request` or
`request.body`. The validator now compares only `trial.get("request_body")` to
the bound map entry. No alternate-schema fallback was added. The existing
negative-only test rejected everything and missed this defect. New positive and
missing-body cases fail before the correction and pass afterward.

`replay_item26.py` reran the actual sample collectors against archived item26-b
receipts with separate tools, without GPU execution or service changes. Both
sides were recollected, not patched in samples.jsonl. All 490 nonvalidation
sample records match the originals exactly. Before/after SHA-256 manifests cover
3,238 original files across item26-a, item26-b, console logs, and launch scripts.
All hashes match. See `analysis.md` and `VALIDATION.md` for paths and commands.

The replay is complete at seven pairs in all 35 cells, but its unchanged timing
gate is FAIL: one cell PASS, 34 FAIL. This supersedes only the earlier statement
that the matrix was unrun. Token-ID identity, aligned TTFT/request-allocation
boundaries, identical total warmup work, quality, and peak-memory qualification
remain unresolved. Gate completeness does not close them.
