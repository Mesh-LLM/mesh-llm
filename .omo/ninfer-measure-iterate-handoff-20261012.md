HANDOFF CONTEXT
===============

Continue the measure-and-iterate work from this handoff. Read the companion original task contract, then verify the live repo and Carrack before acting. This handoff is a continuation prompt, not a declaration that the performance task is complete.

Prepared on 2026-10-12. Live status last checked at 23:31:13 America/Toronto.
All local paths below are relative to the canonical repo unless marked absolute.

USER REQUESTS (AS-IS)
---------------------

Original outcome, verbatim:

"Close the remaining single-request performance gap between our Rust NInfer-derived runtime (crates/mesh-specialize) and upstream NInfer for dense Qwen3.8-27B NVFP4 on the RTX 5090 (Carrack GPU0, SM120a). Implement, measure, and iterate until the completion gates in section 9 pass. A plan, isolated kernel win, or partial speedup does not complete this task."

The numbered original task contract is reproduced verbatim in .omo/ninfer-original-task-contract-20261012.txt. Read it. The originating session is ses_ed77e6469ffeGyArZtrFPd0EtY if the full conversation, including procedural mode instructions and later decisions, needs to be recovered.

Later user instructions, verbatim:

- "Great - continue working, do not stop"
- "By the way - we only need to compare output of our setup to NInfer for correctness, as long as we match or beat them on correct output our acceptance gate should be clear"
- "Make commits, then implement the next MTP-round change, lets just get ahead of the development and test in bulk"
- "monitor the current run so that when it completes, we can immediately evaluate, and then move on to the next item. Every time you launch a test, do not stop monitoring the deployment, by usuing a subagent. The `quick` subagent will return to you, where you can continue the progress. Start the subagent monitoring now. Work through ALL optimizations on your list, do not stop."
- "There is no subagent currently. Do not let runs happen without a monitor"

The user subsequently chose quality parity when asked whether correctness meant bit-exact output or the existing NLL gate. NInfer itself produces different tokens across BF16/FP8 and MTP configurations. Preserve that decision. Do not restore serial-greedy bit equality as the final arithmetic-quality gate without another user instruction.

Current handoff request, verbatim:

"Write a handoff prompt to continue the measure + iteration work, report:

* What the goal is
* How were are working
* How to delegate to subagents
* How to tackle each optimization
* The current TODO list
* The current running trials
* How carrack works, where stuff is, how to run trials, and report
* What each optimization process is and how to go about it"

GOAL
----

Make the Rust runtime's qualified defaults match or beat pinned NInfer on every required single-request prefill, plain-decode, MTP and full-request cell, with the required paired confidence intervals, quality, memory, sanitizer and provenance evidence, then report each completion criterion as PASS or FAIL.

WORK COMPLETED
--------------

I implemented and measured many improvements. These are current mechanisms, not proof that the final matrix passes:

- Direct native artifact byte ranges remain intact. No loader re-layout was added. NVFP4 scales, GDN convolution weights, attention query/gate rows and gate/up ranges keep their native layouts.
- Target decode/verify arenas, graphs, device greedy selection and batched verification output heads remain in use.
- I added the exact-size device pool, removed measured success-path drains, made native MTP row maps and RoPE tables resident, and replaced repeated draft slicing copies with paired SiLU, gather and concatenation kernels. The pool is default-on, capped at 1 GiB total and 64 MiB per parked allocation. It is not a substitute for proving zero per-round allocations.
- I defaulted fused GDN record/fold, gated decode RMSNorm, single-pass RMSNorm v2 and NInfer FP32 SiLU after short-window quality runs. FP64 SiLU was a measured codegen cost on the RTX 5090.
- I defaulted paired FP8 verify, decode K/V, MLP gate/up and two-matrix TMA prefill launches. Unused FP32 output stores are skipped on qualified TMA prefill and prompt-attention paths.
- I defaulted LDM-based A4 prefill, block-scaled FP8 MMA, body-only non-final target prefill chunks and pipelined prompt attention.
- Direct compressed FP8 KV append/attention and graph-compatible positions exist for small-row stream forwards. Native MTP can use an FP8 target cache while the draft keeps its own BF16 cache. The newer BF16 attention-v2 improvements have not been fully ported/qualified on direct FP8 KV.
- I defaulted lane-parallel verify and draft attention v2. These reduced the long-context round and draft-prefill costs. Short-window BF16 quality evidence exists; it is not long-window qualification.
- I added batched, hidden-only draft prefill, then wide draft prefill with default maximum 2048 rows. Non-final draft chunks skip proposal heads. Q8 projections and now the FC stem use one grid across independent five-row windows instead of many launches and copies. This is still a T5 compute schedule, not a true large-token Q8 GEMM.
- I lifted qwen-model-bench to 32767 prompt tokens and added --tokens @FILE to avoid the Linux per-argument length limit.
- I built a pinned matched runner and ran repeated 15-cell sweeps. Those sweeps do not cover the entire requested matrix, and all 15 cells in the latest sweep failed overall.
- I traced a 3.55 GB first-TMA memory increase to the shared::cluster TMA destination. Switching to shared::cta removed that measured increase. Do not reintroduce the cluster form. The result is documented under findings/tma-cta-memory-20261012.md.
- I ran w55 sanitizers on the then-current defaults: 18/18 memcheck, synccheck and racecheck cases were clean. New changes after w55 still need coverage.

CURRENT STATE
-------------

Canonical worktree:

  /Users/ndizazzo/dev/worktrees/ninfer-direct-runtime

Branch:

  codex/issue-1393-feasibility

Verified HEAD:

  ee75e0e47f04a8c7ea62960924333777a26a5423

Only tracked dirty file at the handoff check:

  tools/xtask/src/specialize/stream_speculation.rs

That file belongs to the user's concurrent work. Do not stage, overwrite, revert or silently sync it. Record whether a build includes it if it affects provenance. There are no uncommitted performance edits of mine at this check.

The session's initial cwd, /Users/ndizazzo/.codex/worktrees/issue-1393-feasibility, is not the canonical checkout. Always give workers the absolute canonical path. One previous worker wrote a finding into a stray repo-root KNOWLEDGE directory; that was corrected.

Running trials:

- None at 23:31:13 on 2026-10-12. w63 is DONE, not running.
- w63 lives at /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/w63-fcwin-20261012. Its steps are ptx 0, xtask 0, mtp4 0, and done exists.
- No xtask, Cargo or compute-sanitizer process was active. GPU0 utilization was 0%. ninfer-qwen38 was active again and held 30245 MiB. That idle service residency is not our benchmark peak memory.
- tmux carrack-runs contains many historical idle windows. Their existence is not evidence of a running or queued test. Inspect processes, steps, JSON completion and done markers together.
- Historical w63 monitor: bg_5a9574dd, continuation session ses_eccd5e2d3ffenm8bsMZUC4m3Bn. Do not assume an old monitor survives a new session. Launch a fresh quick monitor for the next GPU trial.

Latest w63 result, independently read from its six JSON samples:

  Prompt       Steady MTP tok/s    Draft prefill ms    Full sequence ms    Token md5
  pg19-512     181.53 / 181.33     19.19 / 19.18       1478.24 / 1479.46   8c845ed3
  wiki-2k      192.62 / 192.68     74.83 / 74.89       1575.97 / 1575.77   4b6b19b4
  pg19-8k      133.67 / 133.73     299.37 / 299.52     2978.93 / 2978.62   343ccf2b

All six have verify_argmax_chain_equal true. Acceptance is approximately 0.6020, 0.6631 and 0.4313 respectively. Token hashes match the corresponding before-FC streams. Against w62 draft-prefill baselines of 19.8/77.6/311 ms, windowed FC improves that phase by about 3%; steady throughput is unchanged. These are two repetitions per prompt, not final paired-seven-repetition parity proof. 32K was not in w63.

The implementation commit ee75e0e47 is made. Its test/evidence and docs commits are still owed. w63 evidence is remote only; the first continuation action is to record it locally.

Latest seven-pair comparison is w56 at older HEAD 2c40c05dc. Read its raw report rather than mixing it with newer short A/B runs:

  Input tokens               106       512       2048       8192       32767
  Plain prefill ours ms      26.70     44.64     163.78     737.25     4042.38
  Plain prefill NInfer ms    30.20     48.32     135.06     568.82     3037.77
  Plain decode ours tok/s    73.68     73.51     73.01      69.96      61.04
  Plain decode NInfer        76.85     76.81     76.36      74.81      69.74
  BF16 MTP inclusive ours    119.12    178.41    180.29     112.01     86.75
  BF16 MTP inclusive NInfer  120.37    195.34    221.72     169.11     203.73
  BF16 MTP full ratio        1.010     1.091     1.232      1.459      1.639

The report's MTP decode column includes draft prefill on our side. It is not steady decode. NInfer's fastest FP8 MTP4 comparison is separate and has larger gaps. w56 measured our rounds at roughly 18.7-21.9 ms against NInfer fastest at 16.0-16.9 ms. Plain peak memory passed all w56 cells; MTP at 32K exceeded NInfer and fastest MTP at 8K also failed memory. Later pool/window changes have not had a complete matched memory rerun.

No current all-metric cell completion is justified. w33's old mtp4@106 PASS is stale. Every cell in the later w39/w52/w56 report fails overall. Required MTP1 and matched FP8 cells are missing from these sweeps.

PENDING TASKS
-------------

Copy these into the new session's live TODO list. Exactly one item should be in_progress; separate atomic implementation, measurement, evidence and cleanup actions as each experiment is chosen. The ordering below is a starting priority, not permission to skip rebuilding the budget.

1. Record w63 evidence and finish the test/docs commits for ee75e0e47. Update the stale FC-still-windowed wording in draft-q8-window and wide_project documentation. Keep the raw before/after references.
2. Rebuild the current millisecond gap budget for plain decode, MTP draft/verify/teacher/fold/host, and prefill at 512/2K/8K. Add 32K phase attribution for the current long-context bottlenecks.
3. Repair matched-runner timing, input identity, context-capacity matching, warmup/cache policy, source provenance and missing metrics before treating its next full run as final proof.
4. Optimize remaining long draft prefill. Windowed Q8 projection and FC launch removal are DONE. Profile the current phase before considering true larger-token Q8 GEMM, persistent wide temporary buffers or larger draft attention tiles.
5. Close long-prefill FP8 A8 projection cost. Consider a measured TK256/fragment/register change. Revisit three-way Q|gate+K+V only with a correct input lifetime and supported dispatch contract, not by enabling the known-broken reuse path.
6. Close 8K/32K prompt-attention cost. Compare pinned NInfer's FP16-V handling, tiling and software pipeline. Current prompt pipeline is already default; avoid redoing it without a new diagnosis.
7. Profile remaining norm/quantizer work and select a measured fusion or dispatch change. Existing single-pass norm and hardware conversion wins are already default; fused norm+FP8 quantize was negative.
8. Reduce MTP round cost to the pinned same-dtype/fastest baseline. Verify still dominates. Persistent draft/teacher buffers, device token/acceptance/correction/fold decisions and whole-round stable-stream graph capture are not fully complete.
9. Close remaining decode codegen gap with shape-matched SASS. FP8 linear+add is a likely remaining row; do not repeat rejected static-unroll/prefetch/codegen-v2 variants unchanged.
10. Complete matched FP8-KV MTP0/1/4 and separately fastest comparisons. Investigate porting qualified attention-v2 efficiency to direct compressed FP8 attention; current direct path still has the older split kernels.
11. Reduce current 8K/32K MTP peak memory. Measure target KV, draft BF16 KV, hidden exports, wide buffers, graph arenas and parked pool sizes separately. The 3.55 GB TMA defect and 8K pool-pollution regression are already fixed.
12. Complete rejection-at-every-position, EOS, output-limit, repeated-rejection, graph replay across position/row-count/session and partial-tile/chunk/long-continuation tests. Exercise supported rows 1/2/4/5/8/9/15/16; a hidden-only wide API is not the normal five-row verification API.
13. Complete long-window quality at context/stride 4096/2048 and 8192/4096 with candidate repeats and same-dtype pinned NInfer references. Short-window score PASS is insufficient.
14. Refresh memcheck/synccheck/racecheck for post-w55 changes, especially new Q8 window tails, CTA TMA and affected pooled lifetime paths. Recheck the original story-128, OUT=12, graph-GDN exit-11 case or retain a minimal tooling-defect proof.
15. Run the full required BF16/FP8 MTP0/1/4 plus fastest matrix at all five input sizes with at least seven measured pairs, raw samples and paired 95% CIs after the runner audit and qualified defaults are settled.
16. Finish PLAN.md, README, findings, asm inventory, before/after/NInfer tables, per-commit model gains and final per-criterion PASS/FAIL. Report Skippy ABI, HTTP serving integration, multi-request scheduling and MoE offload separately as NOT DONE/out of scope.

KEY FILES
---------

1. crates/mesh-specialize/AGENTS.md - crate rules; read global ~/.agents/AGENTS.md too.
2. crates/mesh-specialize/PLAN.md - historical plan and current header; source/raw evidence wins when stale.
3. crates/mesh-specialize/KNOWLEDGE/README.md - index of default, opt-in and negative experiments.
4. crates/mesh-specialize/KNOWLEDGE/findings/quality-gates.md - frozen numeric quality thresholds; later user correctness decision needs documentation reconciliation.
5. crates/mesh-specialize/KNOWLEDGE/findings/matched-w33-20261012.md - includes later w39, w52 and w56 result sections.
6. crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/ - runner, manifest and paired-CI parser.
7. crates/mesh-specialize/KNOWLEDGE/evidence/gap-budget-20261011/ - profiler/op-bench collection and millisecond tables.
8. crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/ - sanitizer matrix and exit-11 investigation.
9. crates/mesh-specialize/src/kernels/cuda/resident_native_mtp_forward/execution/ - wide draft, Q8 projection/FC dispatch and row windows.
10. crates/mesh-specialize/KNOWLEDGE/asm-inventory.md - PTX sites, attribution and modification records.

IMPORTANT DECISIONS
-------------------

- Current source plus dated raw evidence outranks stale summaries. Some findings still say unmeasured or FC runs many windows although later commits superseded them. Read the measured header, source and subsequent finding together.
- For pure plumbing, preserve tokens and prove equality. Arithmetic-changing kernels stay switched off until actual candidate decode/verify quality passes. Some previously qualified defaults need combined-stack and long-window reruns; do not call them fully qualified beyond their evidence.
- Quality parity versus pinned NInfer is the user's chosen arithmetic-correctness definition. Keep verify_argmax_chain_equal and rollback semantics. Do not loosen any numeric quality threshold.
- The pool avoids repeated cuMemFree synchronization, but Buffer::new calls still occur. Count real cuMemAlloc/free calls, pool hits/misses, host/device copies and synchronizations separately. Never report a wrapper call as an actual GPU allocation without saying so.
- Big one-shot wide-prefill buffers filled the pool and caused an 8K steady-round regression. b2b32b78b caps single parked allocations at 64 MiB and restored about 133.7 tok/s from 122.7. Keep that cap invariant until a measured replacement is justified.
- The CTA TMA fix is part of the default code. edeb3d6de replaced shared::cluster destinations with shared::cta and removed the measured memory increase. It also improved short prefill. Do not interpret the observed driver reservation as a general proof about all cluster kernels.
- Final fastest configuration must be one quality-qualified default policy, not per-prompt environmental tuning. Matched BF16 and matched FP8 controls remain separate from fastest-vs-fastest.
- No local history rewrite or push is needed. Preserve the user's dirty file. Some earlier feat commits were made before GPU evidence at the user's request; explicitly finish their evidence commits rather than claiming they were fully verified when written.

EXPLICIT CONSTRAINTS
--------------------

- "Commit locally; never push or open a PR. Refresh HEAD and `git status` first. Never revert work you did not make."
- "There is no remaining loader re-layout. Do not reintroduce one."
- "Use identical timing boundaries on both sides. Never move work outside a timed region to improve a number."
- "Before every GPU run, check that the sha256 of every changed file matches local. A stale mirror caused a false MTP regression earlier."
- "`touch` files after rsync, then rebuild the PTX and xtask."
- "Never rebuild while a run is using the build."
- "Subagents get owned files, exact interfaces and a stop condition: write the file within about 15 reads, never run cargo, ssh or git. The parent owns integration, Cargo, SSH, GPU scheduling and commits."
- "Rust only. Upstream attribution and a modification notice on every port. A SAFETY comment on every unsafe block. Every asm site listed in asm-inventory.md. Files under 1000 lines."
- "Commits use GIT_MASTER=1, in feat/test/docs triples, with evidence under 1 MB per file and no binaries."
- "Before each commit: clippy -D warnings, cargo test, and just no-console-print."
- "Op benches explain results; they never replace these gates."

CONTEXT FOR CONTINUATION
------------------------

A. First actions

Use workdir=/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime for local tool calls. Refresh:

  GIT_MASTER=1 git rev-parse HEAD
  GIT_MASTER=1 git branch --show-current
  GIT_MASTER=1 git status --short
  GIT_MASTER=1 git log --oneline -20

Read ~/.agents/AGENTS.md and relevant /Users/ndizazzo/dev/ai/context/ files: WRITING_STYLE.md, CODING_STYLE.md, WORKTREES.md, COMPUTERS.md, NETWORK.md, GITHUB_PROCEDURE.md. Follow the user's no-push rule over historical plan text. Read the key crate docs and the companion contract.

The old .omo/ulw-notepad.md originally had only 14 lines and stale HEAD/correctness wording. I appended a dated correction pointing to this handoff. Create a fresh durable notepad for the new run; do not treat the old file as complete task state.

Check Carrack using read-only SSH, not a GPU benchmark. Do not stop the production service just to obtain status. Recheck w63 completion, processes and GPU utilization. There is no test to keep monitoring at the handoff timestamp.

Record w63 next. Copy the run directory and /tmp/w63.sh into a new evidence directory, excluding any file over the per-file limit and binaries. Keep all actual sample JSONs, logs, steps, hashes and service receipts. Compare before/after generated arrays and phase times, not just hashes in prose. Write findings/draft-fc-window-20261012.md, add the README index and finish test/docs commits for ee75e0e47. No push.

B. How to delegate

I am the parent integrator. Code workers edit bounded, disjoint owned paths in the canonical Mac repo. The parent reads every changed file, runs Cargo serially, handles SSH/mirror checks, schedules GPU use, verifies the real output and commits.

Use deep-low for a contained Rust/kernel change with a clear contract, deep-high for a genuinely unresolved cross-module or numerical tradeoff. Use explore for code relationships and librarian for pinned upstream source/API research. Consult Oracle for an unresolved design or after two failed diagnosis approaches; wait for its answer before implementing the dependent change. Load programming for Rust, debugging for a reproduced bug, git-master for git, and unslop for findings. benchmark-model-carrack is a GGUF/llama-benchy workflow and is not this benchmark.

Every worker prompt must include TASK/EXPECTED OUTCOME/REQUIRED TOOLS/MUST DO/MUST NOT DO/CONTEXT, plus a concrete GOAL, STOP WHEN and EVIDENCE. Give exact owned absolute paths, host/device ABI, resource limits and defaults. Tell the worker to read tests first, finish within about 15 focused reads, and stop on incompatible interfaces rather than edit neighboring owners.

Example implementation delegation:

  task(category="deep-low", load_skills=["programming"], run_in_background=true,
       description="Profile-backed Q8 prefill change",
       prompt="TASK/GOAL: implement the specified one-kernel change in the canonical repo /Users/ndizazzo/dev/worktrees/ninfer-direct-runtime. EXPECTED OUTCOME: opt-in candidate plus adjacent tests and finding, not a performance claim. REQUIRED TOOLS: read, rg, apply_patch, diagnostics. MUST DO: preserve the exact ABI and tensor lifetimes supplied here; own only [explicit paths]; preserve upstream notices and SAFETY comments; list every new asm site. MUST NOT DO: Cargo, SSH, git, GPU tests, commits, edits to tools/xtask/src/specialize/stream_speculation.rs, or unrelated defaults. CONTEXT: [exact code/shape/profile references]. STOP WHEN: owned edits and tests are written, or the stated interface is impossible. EVIDENCE: changed paths, ABI/resource assumptions, numerical differences, intended parent commands and risks.")

Do not use a placeholder-filled brief as the actual request. Fill it from source and the refreshed budget. Keep implementation workers off shared files unless execution is serialized. Reuse ses_... for follow-ups; bg_... is only for result collection after the real completion notification.

The quick monitor is a deliberate exception to the no-SSH rule. The user explicitly requested read-only SSH monitoring by subagents. It must not build, launch another GPU process, edit source, commit or stop services. For each trial:

  task(category="quick", load_skills=[], run_in_background=true,
       description="Monitor the named Carrack trial",
       prompt="1. Poll the explicit trial directory on carrack.patio51.com every 60 seconds. 2. Read steps, JSON completion/error fields, logs and service state; do not trust a wrapper rc alone. 3. Report immediately when the named completion marker exists or an application/sanitizer failure appears. 4. Do not modify files, build, launch GPU work, stop services or run git. GOAL: the parent can evaluate this one trial as soon as it finishes. STOP WHEN: completion/failure is verified, or monitoring cannot continue. EVIDENCE: timestamp, exact artifact paths, phase metrics, per-sample exits, token-array hashes and restoration state. CONTEXT: [trial/script/phase paths and expected case list].")

A monitor that times out, disappears or exits early must be replaced while the trial continues. Do not let a trial run unattended. Do not falsely claim an old bg task is active. While the monitor waits, continue unrelated local implementation or docs; use the alt build target. Never rebuild the main artifacts it is measuring.

C. The optimization loop

1. Verify HEAD, dirty state, matched source hashes, GPU exclusivity and pinned baseline. Read tests and the existing negative evidence for the proposed change.
2. Rebuild the gap budget in milliseconds. Select the largest unexplained/unclosed row. Explain shape, launch multiplier, dtype and cold/warm boundaries. Eager per-launch profile totals are not graph replay time.
3. Define scenarios before editing: shape/row/tail/chunk boundary, graph/eager, adjacent decode/verify/prefill path and expected binary output/quality conditions. Separate pure plumbing from changed arithmetic.
4. Write a diagnosis from SASS or profile/op-bench evidence. Then implement one switched experiment. Default stays qualified until the candidate passes its required gates.
5. Run local lint/tests and Linux host/NVPTX build. Inspect ptxas registers, spill/local memory, shared bytes and SM120 subpartition limits. A Mac build does not compile the Linux-only CUDA host modules.
6. Freeze before/after artifacts or record their hashes. Sync every owned changed file, compare local/remote SHA256, touch, rebuild only while idle. Write a unique trial script, explicit per-sample exits and a cleanup trap. Launch one GPU trial plus its quick monitor.
7. Inspect raw phase times, tokens, acceptance and full request. A higher MTP tok/s can be only a different acceptance sequence; use actual measured round durations. The approximation (1 + depth * acceptance) / rate is only a diagnosis aid, not final accounting at EOS/output tails.
8. If arithmetic changes, score the candidate stack in decode and verify with its own deterministic repeat and same-dtype pinned NInfer references. Check degeneration and long windows where applicable. Run new-kernel sanitizers and edge scenarios.
9. Promote only a qualified model-level win, not a kernel-only speedup. Keep negatives and failed samples. Commit implementation/test-evidence/docs locally, update the TODO immediately, rebuild the budget and select the next row.
10. Once all defaults are settled, run the complete paired matrix and reviewer gate. Stop only when the original completion criteria pass, or report a real measured blocker per failing cell. Do not stop at a plan or improvement percentage.

D. Carrack runbook

Use these locations on Carrack:

  SSH alias   carrack.patio51.com
  R           /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
  S           $R/target/specialize
  W           /home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927
  MODEL       /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer
  NINFER      /home/ndizazzo/dev/oss/ninfer
  SERVE       $NINFER/build/apps/ninfer-serve
  OP BENCHES  $NINFER/build/bench/ninfer_*_bench
  XTASK       $R/target/release/xtask
  PTX         $S/probes.ptx
  ALT TARGET  /home/ndizazzo/dev/mesh/target-alt

GPU0 is RTX 5090/SM120a. GPU1 is RTX 3080 and is not the target. Plain ssh carrack failed earlier; use the verified alias. Remote shell is zsh; run multi-line commands through bash. Do not invent another host or source path.

Pinned reference:

  d44ab58408aa389728cd8b1ee50179527e1f3e0d
  model SHA256 74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82

Driver at the handoff was 615.71.09. Historical ptxas was CUDA 13.4, V13.4.92. Refresh compiler/driver/build flags and loaded PTX/xtask hashes in every manifest. The mirror git HEAD is not the canonical source revision because it is rsync-fed; record the canonical HEAD, dirty state and source SHA set separately.

Sync from the canonical Mac workdir, without --delete and without the user's dirty file:

  rsync -a --exclude target --exclude kernels/nvptx/target \
    crates/mesh-specialize/ \
    carrack.patio51.com:/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/crates/mesh-specialize/

If your experiment owns an xtask file, sync that exact file separately. Do not broadly sync tools/xtask. Maintain an explicit list of every source/build-script change since the last measured build, including committed changes. Run shasum -a 256 locally and sha256sum remotely on that same list, compare all digests, then touch the remote owned files. A matching digest for only one file is insufficient.

Toolchain initialization inside the remote bash script:

  export S2=/home/ndizazzo/dev/mesh/issue1393-q4-snapshot-20260930/target
  export RUSTUP_HOME=$S2/q8-rustup CARGO_HOME=$S2/q8-rust-cargo
  export PATH=$S2/q8-rust-cargo/bin:/usr/local/cuda/bin:$PATH

S2 must be assigned before the next export expands it. The main build slot is parent-owned and Cargo commands are serial:

  just with-lld cargo build --release -p xtask
  just with-lld cargo test -p mesh-specialize --all-features
  just specialize-ptx

Use workdir R. /tmp/ptx.sh and /tmp/ctest.sh are historical conveniences, but contain pipelines that can hide underlying failures. Prefer direct commands with set -euo pipefail and full logs, or explicitly check each Cargo/ptxas exit. Verify the output files and entry/resource records, not just the script's rc.

Safe host build while a GPU trial uses the main target:

  CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/target-alt \
    nice just with-lld cargo build --release -p xtask

Safe alternate NVPTX build:

  RUSTC=$(rustup which --toolchain nightly-2026-09-25 rustc) \
  RUSTC_WRAPPER= RUSTFLAGS=-Ctarget-cpu=sm_120a \
    rustup run nightly-2026-09-25 cargo build \
      --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml \
      --target nvptx64-nvidia-cuda -Zbuild-std=core --release \
      --target-dir /home/ndizazzo/dev/mesh/target-alt/nvptx

Do not copy the alt result over probes.ptx while the main test runs. Build variants into immutable directories if comparing binaries rather than switches.

GPU exclusivity and restoration:

  source "$W/gpu-exclusive.sh"
  gpu_exclusive_begin

The helper owns stopping/restoring originally active ninfer-qwen38 and battlecity-comfy units and records process/clock samples. Preserve its EXIT trap when adding your own. After every run verify ninfer-qwen38 is active if it was active before, and http://127.0.0.1:1235/health returns 200. Restore other units the helper stopped. Do not leave a benchmark server, sampler, child process or port behind. Do not kill the user's historical tmux sessions indiscriminately.

Trial script structure: unique $S/wNN-name-YYYYMMDD directory; save the exact script/env/source/build hashes; explicit steps and each application exit; logs and raw JSON; cleanup/restoration receipts; done only after cleanup. Launch with tmux new-window -t carrack-runs -n <unique-name> "bash /tmp/<trial>.sh". Then immediately launch the quick monitor. /tmp/progress.log, /tmp/status.sh and /tmp/watch.sh supplement the monitor.

Short model A/B helper, inside a parent-owned exclusive trial:

  ORDER='before= candidate=MESH_SPECIALIZE_EXPERIMENT=on before2= candidate2=MESH_SPECIALIZE_EXPERIMENT=on' \
  SPEC=off OUT=256 PROMPTS='pg19-512 story-128' T="$S/<unique>/decode" \
    bash /tmp/spec.sh

For MTP use SPEC=mtp4 or mtp1. /tmp/spec.sh uses one repetition and reads comma token files in W. It clears MESH_SPECIALIZE_* variables and passes the label's env overrides. Its recursive stdout extraction can show multiple acceptance objects; use the actual repetition/speculation fields. It may return 0 even when a sample failed. Inspect every sample JSON/log and application exit.

For 32767 tokens use the model bench directly with --tokens @FILE, not a huge --tokens "$(cat ...)" argument:

  env MESH_SPECIALIZE_SPECULATION=mtp4 CUDA_VISIBLE_DEVICES=0 \
    systemd-run --user --scope --quiet -p MemoryMax=32G \
    timeout --kill-after=30s 1800 "$XTASK" specialize qwen-model-bench \
      --artifact "$MODEL" --tokens "@$W/tokens-wiki-32k.txt" \
      --output-tokens 256 --repetitions 1 --ptx "$PTX" --device 0 \
      --output "$S/<unique>/mtp4-32k.json"

Generate/verify the 32K file from matched-prompts.json before using this example; do not assume this particular filename already exists. The matched runner generates its own verified inputs/*.txt files.

Prefill helper:

  ARMS='before= candidate=MESH_SPECIALIZE_EXPERIMENT=on' \
  PROMPTS='pg19-512 story-128' T="$S/<unique>/prefill" bash /tmp/arms.sh

It normally uses OUT=32 and two repetitions. Chunk helper:

  ORDER='d2048 <registered-candidate-label>' \
    bash "$S/chunk-bench-w2.sh" <new-trial-name>

The chunk script uses chunk size 2048, wiki-2k/pg19-8k, two reversed rounds and two repetitions per arm, with 32 outputs. Register a new env_of label explicitly. Use an absolute script path because old scripts copy/hash $0 after changing directory. Do not reuse an existing output directory.

Current helper labels include prof, s2, s3np, s4, stma, triple, ri and ritri. Inspect their definitions. s4 comparisons need PAIR=off explicitly; defaults otherwise mask or reject unsupported combinations. triple/ri/ritri are known blocked/broken configurations, not qualified options.

E. Profiling and numerical procedure

Gap collection:

  STAGES=ours PROMPTS='pg19-512 wiki-2k pg19-8k' NSYS=off \
    bash "$R/crates/mesh-specialize/KNOWLEDGE/evidence/gap-budget-20261011/collect.sh" <unique-budget>

Run the NInfer stage too when a new pinned/op-cache baseline is needed. Check each bench's accepted flags and actual shape. Record both cold and warm. A failed --help invocation is not a successful op benchmark. Generate the budget with budget.py --trial "$S/<unique-budget>" --out-md ... --out-json ....

For launch profiles set EXECUTION=stream, DECODE_GRAPH=off, VERIFY_GRAPH=off and STREAM_PROFILE=decode|verify|prefill. The model bench handles long prompts now. Chunked prefill has a separate untimed export in .stream_profile.kernels.groups; use ORDER=prof with the chunk helper. STREAM_PROFILE synchronizes individual launches, so use it for diagnosis and independent timed graph runs for actual throughput. Do not multiply one 2K attention profile by four and call that a full 8K profile.

Old class totals combine FP8 GDN input, attention input and MLP projections. NInfer often fuses weight ranges into one op. Decompose by shape and launch count before assigning a millisecond gap. E.g. the historical verify '+1.4 ms FP8' class included unmatched MLP gate/up work; it was not all one codegen defect.

SASS: use ptxas and cuobjdump on the exact before/candidate cubin and pinned NInfer kernel. Dump only named functions, not every fatbin in the build; a previous whole-build dump was 26 GB and timed out. Existing CPU-only artifacts are under $S/sass-trio-20261012. Compare register/local/shared resources, LDG width/cache operators, conversion/MMA/FMA mix, reduction shuffles and load/MMA interleaving. Validate the executed symbol via dispatch counters and runtime resource reports.

Quality command template, with candidate-specific repeats:

  env MESH_SPECIALIZE_EXECUTION=stream \
      MESH_SPECIALIZE_SCORE_MODE=decode \
      MESH_SPECIALIZE_SCORE_LOGITS_HASH=on \
      MESH_SPECIALIZE_EXPERIMENT=on \
    systemd-run --user --scope --quiet -p MemoryMax=16G -p MemorySwapMax=0 \
    timeout --kill-after=30s 7200 "$XTASK" specialize qwen-model-score \
      --artifact "$MODEL" --streams "$W/ppl-slice-streams.json" \
      --context 512 --stride 256 --ptx "$PTX" --device 0 \
      --output "$S/<unique-score>/candidate"

Run a second candidate into candidate-repeat and a same-mode control. EXECUTION=stream is essential: the scorer's unset execution can choose the legacy runtime and falsely qualify the wrong implementation. Use SCORE_MODE=verify for verification dispatch. Read /tmp/score-w37.sh or /tmp/score-w18.sh as templates, but validate their candidates before copying.

Comparator example from workdir R:

  python3 crates/mesh-specialize/validation/scripts/compare_scores.py \
    --control "$S/<unique-score>/control" \
    --candidate "$S/<unique-score>/candidate" \
    --repeat "$S/<unique-score>/candidate-repeat" --decode-only \
    --ninfer "$W/ninfer-matched-2/ppl-bf16-c512-s256/report.json" \
    --output "$S/<unique-score>/comparison.json"

Omit --decode-only for verify. A control repeat cannot prove candidate determinism. Decode and verify comparisons must use the same scoring mode on both internal sides. FP8 candidates require the FP8 NInfer reference. Required thresholds remain overall relative NLL increase <=0.5%, each domain <=1.0%, fewer than 0.1% targets losing >2 nats, and at most 0.1% above NInfer on identical windows/dtype. Hashes must repeat exactly, dispatch counters must show the candidate, and generation must not degenerate.

Run 4096/2048 and 8192/4096 for any long-context-changing schedule. Inspect current scorer bounds and obtain matching pinned NInfer reference reports if absent; do not silently mark these rows optional. Existing W/ninfer-matched-2 includes BF16/FP8 c512 references and a BF16 c4096 reference; verify any c8192 report rather than invent one.

Sanitizer harness:

  CASES='decode-nograph decode-graph mtp4-pg19 mtp4-pg19-nograph prefill-pg19 chunk-wiki2k' \
  TOOLS='memcheck synccheck racecheck' \
    bash "$R/crates/mesh-specialize/KNOWLEDGE/evidence/sanitizer-20261011/san.sh" <unique-san>

Use --launch-count/skip for long racecheck, but track which new kernels and tails actually execute. w55's clean report predates later Q8 windows and other edits. Re-run the original story-128 OUT=12 graph-GDN failure case, not only PG19. Exit-11 with zero kernel errors is still an unresolved application/tool issue until reproduced/cleared with an exact binary or proven by a minimal tooling reproducer.

F. Per-optimization continuation cards

Long prefill FP8 A8: profile the executed t64r128 mxf8 path and paired matrices against pinned NInfer's segmented 64x128x256 path. NInfer uses more K work per tile and fused output ranges; our weight/scale/store/pipeline behavior still differs. S2/S4 stage-count trials were negative, including after CTA TMA, and should not be repeated unchanged. Choose a new measured fragment/K-tile/resource mechanism. Test 512, 2K, 8K and 32K plus partial tiles and short dispatch. Require full-request improvement and bounded registers/shared occupancy.

Three-way prefill: d47bdc43f's triple wrote bad outputs because Q's quantized input died before K/V outputs in the arena and could alias them. 8dd123bd7 only allows it when reusable input stays live. The reuse-input schedule is rejected with default ninfer verify and A16 decode in functions.rs. Fix the lifetime/dispatch contract explicitly if pursuing it; never bypass the checks or promote the invalid story-only result. Pair launch is already qualified default.

Prompt attention: the current 64x64 pipelined kernel is default and yielded a modest long-context win. Pinned NInfer already pipelines ldmatrix, V loading during QK, K prefetch during PV and full-tile masking specialization. Our shared BF16-to-FP16 V conversion remains extra work. An FP16-V cache/append variant changes arithmetic and layout; keep BF16 control, graph/rollback compatibility, long-window scores and sanitizer coverage. Do not apply a 16-head upstream dispatch blindly to this 24-head model.

Draft prefill: current head skip, wide rows and windowed Q8 projection/FC are all done. w63 should be recorded first. Remaining windows still compute T5 tensor-core columns, so true wider Q8 GEMM could reuse weights across more rows, but its summation/tail behavior needs diagnosis and validation. Compare target and draft prefill separately and total request, not only the steady output rate. Test rows 1/2/4/5/6/8/9/15/16, 2047/2048/2049 and the 32K tail. Prevent large scratch buffers from polluting the round's pool.

MTP rounds: re-profile current verify, draft, teacher, fold and host, including the steady 8K/32K cache. Count remaining allocs/copies/syncs and confirm one stream. A device-control kernel previously saved only tiny readback work; it did not capture the entire round. Stable device proposals, acceptance length, correction tokens, teacher updates and rollback bindings are required for a true round graph. Change one dependency at a time and check rejection/EOS/output caps and row-count replay before capturing. Preserve exact session lifetimes across nonblocking streams.

Decode: short decode is still about 4% behind, and 32K is worse. Rebuild a same-dtype token budget after the latest defaults. NInfer SiLU already removed the FP64 epilogue cost. Prior codegen-v2/full-unroll/prefetch attempts lost. Focus on the actual residual FP8-add/input/attention row, compare instruction schedules and verify reductions, and measure whole model, not an isolated GEMV.

FP8 KV: direct compressed append/attention and graph positions are implemented, but the BF16 lane-parallel v2 speedups are not automatically used by direct FP8. Compare KV dtype/control explicitly. Qualify decode and verify at all required long windows, append/replay/split boundaries and rejected prefixes. Keep the draft's independent BF16 state separate from the target dtype. Only call FP8 the fastest policy if its full-request and memory results actually win with the same quality gate.

Memory: plain short memory now fits after CTA TMA. MTP long-context peaks still include target/draft caches, wide hidden exports, arenas, graph bindings and parked buffers. Use ALLOC_TRACE and LAUNCH_MEM_TRACE diagnostics with graphs off only; those traces force synchronization and are not performance measurements. Allocate/transfer counters required by the final report still need proper instrumentation. Remove a raw arena slot only after proving every active writer no longer needs it; a null-store skip alone does not prove the allocation can disappear.

Validation work: not a substitute for speed work, but missing rows block completion. Build a coverage ledger linking each kernel/default to its quality windows, row/tail scenarios and all three sanitizer tools. Existing short NLL results must not stand in for long-window or speculative state semantics. Reconcile docs with the user's quality-parity decision without changing frozen numerical limits.

G. Matched runner: audit before final use

Runner location:

  $R/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/run-matched.sh

Complete requested invocation, after missing modes/quality/boundaries are resolved:

  REPS=7 FP8_KV_OURS=on \
  CONFIGS='mtp0-bf16 mtp1-bf16 mtp4-bf16 mtp0-fp8 mtp1-fp8 mtp4-fp8 fastest' \
  INPUTS='story-128:106 pg19-512:512 wiki-2k:2048 pg19-8k:8192 wiki-32k:32767' \
    bash "$R/crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/run-matched.sh" \
      "$S/<unique-final>/run"

A fully supported matrix has 35 config/input cells and at least 490 measured side samples at seven pairs. Actual historical sweeps used only mtp0-bf16, mtp4-bf16 and fastest: 15 cells, 210 side samples. FP8_KV_OURS defaults off, so forgetting to set it produces unsupported matched-FP8 cells. Check MTP1 upstream flags and actual support.

Do not treat this current script as final-qualified yet. Known defects/missing proof:

- NInfer uses context and KV capacity 40960; ours chooses capacity from prompt/output. Add/verify matched capacity rather than accepting the asymmetry.
- Exact token arrays come from our matched-prompts file, whereas NInfer gets chat messages from ninfer-plan. Prove the upstream template yields the same token IDs, not just the same count.
- Greedy/stop/output/EOS and zero penalties must match. BF16 matched MTP lacks --lm-head-draft unless NINFER_MTP_EXTRA supplies it; fastest includes it. Audit intent and support, do not conflate baseline configurations.
- Our gated decode metric currently prefers decode-including-draft-prefill. Steady decode is only in info.decode_excl_draft_prefill_tok_s. Report both correctly; never disguise one as the other.
- Our TTFT is currently target prefill time. Inspect whether draft preparation delays actual first emitted output and measure identical boundaries on both runtimes.
- NInfer's target-prefill/draft-prefill split is not separately instrumented. Our full timer and NInfer server total have not been proven to include the same session/allocation/capture/preparation work.
- Warmup/process policy differs: ours is fresh per cell with its warmup; NInfer server is fresh per config/rep and uses one warmup before multiple input requests. Cache reuse is disabled but warmup behavior still needs matching.
- Required allocation, transfer and synchronization counts are null. Upstream graph capture/replay metrics are also absent. Instrument rather than fabricate zero.
- Record canonical source HEAD/dirty source hashes, not only mirror git HEAD. Capture model SHA on both sides, driver/compiler/flags/PTX/xtask and all settings.
- report_rc is logged but is not propagated as the shell exit status. A done marker or run 0 means execution completed, not the comparison gates passed. Fix or explicitly check report.json.

The paired stats tool writes bootstrap and log-t 95% intervals. Check paired IDs/order and the actual verdict definition against the contract: our median must match or beat NInfer, and the paired CI must exclude a regression larger than 3%. Overlap is parity, not a speedup. Required quality and memory gates must participate in the final verdict, not remain informational rows.

H. Evidence, commits and reports

Hash on Carrack, for the exact repetition schema used:

  jq -c '[.repetitions[].generated_token_ids]' "$JSON" | md5sum

This includes jq's compact JSON and newline. It is not Python's default JSON formatting and is not the same as hashing repetition 0 alone. Compare arrays directly as well. Current default references from comparable experiments:

  Plain decode OUT=256, one repetition: pg19-512 9969b648, story-128 075581b5.
  Prefill helper OUT=32, two repetitions: pg19-512 e5ae2afa, story-128 83ec6843.
  Chunk helper OUT=32, two repetitions: wiki-2k f5bed0c4, pg19-8k 81a4a05a.
  Current MTP4 OUT=256, one repetition: pg19-512 8c845ed3, wiki-2k 4b6b19b4, pg19-8k 343ccf2b.

Arithmetic-qualified defaults superseded the original HEAD a957d4237 hashes. Do not demand those old bits from the new arithmetic stack; use an exact same-build control for plumbing tests.

Read nested .repetitions fields, not null top-level totals. Chunked prefill uses prefill_tokens_per_second; model bench uses prefill_input_tokens_per_second. MTP steady rate excludes draft prefill, while decode_including_draft_prefill_tokens_per_second includes it. Preserve denominators/output counts, actual rounds and EOS limits.

Keep raw samples on Carrack; copy evidence into crates/mesh-specialize/KNOWLEDGE/evidence/<dated-experiment>/ with files below 1 MB and no cubins/binaries. Do not discard a failed run or silently truncate evidence to fit. Split readable summaries and retain a remote hash/location for larger files.

Each finding should state status Default/Opt-in/Negative/Blocked, canonical measured commit, source/build/model hashes, GPU/driver/toolchain/clocks, exact commands and settings, before/after/NInfer phase times, token/quality/sanitizer evidence, limitations and the durable diagnosis. Update the README index and asm inventory.

Before each local commit run the required real tests, clippy -D warnings and just no-console-print. Linux CUDA modules need Linux tests/build in addition to Mac checks. Read git log --oneline -20 and git log -5 -- <owned paths> with GIT_MASTER=1. Stage only explicit owned paths; never git add -A in this dirty worktree. Match feat(specialize)/test(specialize)/docs(specialize) style. No push, PR, amend, reset or revert of others' work.

Status updates should give the measured bottleneck, gate passed/failed, candidate being tested, exact running/queued trial plus active monitor, and next experiment. Distinguish DONE, running, queued, blocked and NOT RUN. A higher rate due to changed acceptance is not a round-cost win.

Final delivery still needs qualified defaults, full pinned runner/manifest, complete raw paired matrix, before/after/NInfer tables, current gap budget, updated docs/asm inventory, model gains attributed to commits, full provenance, limitations and a PASS/FAIL for every original criterion. Skippy ABI, HTTP serving implementation, scheduling and MoE offload remain separately NOT DONE. Do not call the task complete until those performance and validation conditions actually hold.

TO CONTINUE IN A NEW SESSION
---------------------------

Open a new session in the canonical repo and give it this instruction:

  Read .omo/ninfer-measure-iterate-handoff-20261012.md and .omo/ninfer-original-task-contract-20261012.txt. Continue from the verified state. First record w63 and its owed test/docs commits, refresh the current gap budget, then implement and queue the next measured optimization. Launch a quick monitor for every GPU trial and keep developing disjoint work while it runs. Do not push or stage the user's tools/xtask/src/specialize/stream_speculation.rs. Finish only when the original completion gates pass, or provide a measured per-cell blocker report.

These files are in ignored .omo and are not committed. No new performance changes, commits or GPU trials were made while writing this handoff.
