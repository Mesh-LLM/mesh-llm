# FP8 prompt attention v2, 2026-10-23

## Scope and selection

Lane p1-attn, branch prefill/p1-attn, base 0deaea643. Reference NInfer
64d10fbf, read-only sources under ops/softmax_attention. The measured 32K
producer gap is 1055.4 versus 763.4 ms; merge 72.5 versus 54.2 ms.
These are baseline measurements, not measurements of this candidate.

MESH_SPECIALIZE_KV_FP8_PROMPT_MMA_V2=off|on defaults off and is OnceLock cached.
Invalid values fail. On requires MESH_SPECIALIZE_KV_FP8_PROMPT_MMA=on and all
its existing prerequisites: FP8 KV, grouped rotated-K readers, ninfer tiled
prompt schedule, no direct prompt conflict. The cache remains K_ROTATED,
V unrotated, and partials remain [split,row,24,258] FP32 with 256 values,
unscaled maximum, and sum. Outputs remain compact BF16 plus optional FP32.
Off preserves the existing kernel names, launch arguments, geometry, and order.

## Source comparison and decisions

- NInfer mxfp8_tiled_mma.cuh double-buffers QK A/B fragments and pairs adjacent
  N tiles in one x4 B load. V1 loads one B tile immediately before each MMA,
  discarding the duplicate high pair. V2 issues the next contraction's A and
  four B loads before the current eight MMAs. QK ldmatrix count falls from
  72 to 40 per key tile; contraction and accumulation order stay the same.
- Both implementations rotate and quantize Q once per CTA. V2 reuses v1 stage_q
  exactly, including Hadamard order, zero-row handling, division and E4M3
  rounding. Two FP32 row scales are loaded after the prologue barrier and
  retained instead of reloaded by scores on every tile.
- Both already use convert V, QK, scale, barrier, next-tile issue, softmax, PV,
  wait, barrier. Preserve that order. V2 stages paired K/V code chunks in one
  loop and stores native FP16 scales, reducing shared memory by 256 bytes.
  V conversion expands eight channels per iteration with one scale load;
  each pair uses the exact existing FP32 multiply then FP16 RNE conversion.
- V1's measured 255 registers and 64-byte spill stores / 56-byte spill loads
  are not acceptable evidence for v2. V2 gets an entry-local .maxnreg 249
  directive through the existing loader preparation pattern, not a module-wide
  JIT cap. Target is <=249 registers, zero local bytes. This remains unmeasured.
  NInfer's instances.h actually instantiates the default schedule cap of 255;
  249 is its observed allocation, not its source cap. The v2 249 cap is an
  explicit experiment, and the check rejects local-memory use rather than
  treating the cap itself as proof of spill removal.
  An initial local build exposed an 8-byte compiler local array in dynamically
  indexed V scales; selecting the FP16 half with a shift removes that cause.
  Rebuilt PTX has no .local declarations or ld/st.local in either v2 entry.
  That is compiler-IR evidence only; ptxas may still spill physical registers.
- NInfer tiled_merge.cuh assigns one warp per row and eight rows per CTA.
  V2 follows that geometry: each split max/sum is read by one lane and weights
  are shuffled to all channel lanes. It deliberately retains serial split
  summation and division rather than NInfer's tree sum and reciprocal, avoiding
  an unnecessary arithmetic change. There are eight output channels per lane.
- The existing CUDA resource-query method moved unchanged to
  src/kernels/cuda/driver_function_resources.rs so the touched driver stays
  below the lane's 1,000-line limit. The op check uses its real JIT attributes.
- NInfer plan.cpp minimizes waves/splits, not the absolute padding of v1's
  selector, then caps live splits at ceil(keys/512). For all sixteen 2048-row
  chunks on 170 SMs, v1 chooses 7; NInfer/v2 choose 4 at past=0 and 7 at past
  2048,4096,...,30720. V2 adopts that selector only. It retains v1's per-query-CTA
  contiguous partition boundaries instead of NInfer's global proportional
  boundaries, to isolate scheduling from another arithmetic change.

## Launch and expected resources

| Entry | Grid | Block | Dynamic shared | Register expectation |
| --- | --- | --- | --- | --- |
| attention_prompt_fp8_mma_v2_k_rotated | [ceil(rows/128),24,splits] | [256,1,1] | 99,072 B | <=249, zero local bytes; unverified |
| attention_prompt_fp8_mma_v2_merge | [ceil(rows*24/8),1,1] | [256,1,1] | 0 | about 32-64; unverified |

At rows=2048 the producer grid is [16,24,4] for the first chunk and [16,24,7]
thereafter; merge is [6144,1,1]. No new shared symbol is declared. The common
attention_prompt_shared extern is declared once at module scope. Raw rustc PTX
does not contain host-injected register directives; use Module::load or add
those exact entry directives before an offline ptxas resource comparison.

## Arithmetic and operation check

Run on Carrack, not on the local lane host:

    xtask specialize kv-fp8-prompt-mma-v2-check --ptx PATH --device 0 --output NEW_FILE

It covers rows {9,64,2048} x past {0,2047,8191,30719}, all combinations.
For each, it tests splits 1, v1-selected, v2-selected, and 8 after deduplication.
Both outputs are compared to v1 over every row/head/channel. V2 also uses the
unchanged host FP64 inverse-H256 dequantized cache reference and sampled query
rows from kv-fp8-prompt-mma-check. Host raw/BF16 max absolute error <=2e-2,
mean <=2e-3. Guard tails, finite values, append status, repeatability and null
raw output are checked. Selected production schedules are compared separately.
The check prints JSON all_passed, resources and synthetic event timing; timing
is not full-model prefill evidence. all_passed also requires <=249 producer
registers and zero local bytes so a register cap cannot conceal spilling.

At identical splits the primitive arithmetic and accumulation order are retained;
expect bit equality, with an enforced raw comparison bound of max 1e-6 and mean
1e-7 to catch scheduling errors. BF16 uses no looser than the existing 2e-2/2e-3
bound and reports bit equality separately. The split-policy change regroups online
FP32 accumulation. Different online maxima can also move FP16 probability rounding
at partition boundaries, a property of the existing FP16-P algorithm. Therefore
no universal FP32-only error theorem is claimed across different split counts.
For the specified fixtures expect raw/BF16 differences within 2e-2 maximum and
2e-3 mean, enforced against both v1 and the host reference. No changed Q/K/V
quantizer, exp2 formula, FP16 conversion, or MMA precision is introduced.

## Validation and limits

The final sequence after the resource-method extraction exited 0. Every Cargo
command ran through the root cargo-slot.sh, from lanes/p1-attn, in this order:

| Command, after cargo-slot.sh | Exit | Evidence |
| --- | --- | --- |
| fmt --all -- --check | 0 | Workspace format clean |
| clippy -p mesh-specialize --all-targets -- -D warnings | 0 | Native target |
| clippy -p mesh-specialize --all-targets --target x86_64-unknown-linux-gnu -- -D warnings | 0 | CUDA host code checked |
| clippy -p xtask --all-targets -- -D warnings | 0 | New command registration checked |
| test -p mesh-specialize --lib | 0 | 936 passed, 0 failed, 0 ignored |
| +nightly-2026-09-25 build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release | 0 | Both v2 entries emitted |

Host commands used env -u RUSTFLAGS. NVPTX used RUSTFLAGS=-Ctarget-cpu=sm_120a
and CARGO_TARGET_DIR=<lane-root>/targets/nvptx-p1-attn. Preparatory fmt -p
mesh-specialize, rustfmt --edition 2024 on the two device files, and
just hooks-install also exited 0. A full PTX scan found no duplicate shared
declarations within any entry, one global attention_prompt_shared declaration,
and no local-memory instruction/declaration in either v2 entry. The producer has
104 static ldmatrix sites, versus v1's 136, including the unchanged 64 PV loads.
An initial Linux Clippy pass failed with E0603
because the nested v2 trial module was visible only to its CUDA parent. Its
visibility now matches the public check wrapper and both Clippy targets pass.
The development NVPTX build passed on macOS
arm64 with nightly-2026-09-25, target sm_120a. It reports seven existing warnings
outside the new files: two unnecessary unsafe blocks in fp8_a8_prefill_tma_tiles.rs
and five unused functions in native_mtp_q8_projection/instructions.rs.
No CUDA device is available in this lane, and the contract
forbids GPU execution here. CUDA JIT/ptxas counts, spill elimination, sanitizer
checks, output bounds and throughput improvement are NOTRUN, not qualified.
The parent must run the operation check and matched 8K/32K whole-prompt timing
on Carrack before treating the measured gap as closed or promoting the flag.
