# Small prefill kernels, 2026-10-23

Opt-in `MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on`; unset or `off` preserves the
existing launches, arguments and ordering. Other values fail startup. The selector
is cached with OnceLock. This lane targets the small-kernel gaps measured against
NInfer 64d10fbf in `evidence/rematch-20261023/prefill-attribution.md`.

## Design

All device implementations are independent Rust NVPTX entries. Existing device
sources are unchanged. Explicit prompt forwards carry a prefill head variant;
ordinary decode and every-row verify, including graph capture, keep their old
kernel handles. Prompt chunks, including one-row tails at nonzero past, use the
explicit prefill entry. With the flag off that entry delegates to the old forward,
including its graph admission behavior. The final vocabulary head is unchanged.

| New entry | Launch | Expected shared/register behavior |
| --- | --- | --- |
| `fp8_quantize_bf16_rows` | rows x 256 threads | 32 B static shared; 34 packed BF16 words retained per thread at K17408; register allocation requires ptxas |
| `gdn_qk_norm_rows` | ceil(rows*key_heads/8) x 256 | No shared; eight warps own eight independent Q/K head pairs |
| `attention_qk_prepare_rows` | ceil(rows*heads/8) x 256 | No shared; eight warps own heads, norm and RoPE remain fused |
| `attention_gate_bf16_rows` | ceil(count/2048) x 256 | No shared; aligned BF16x8 loads, original scalar arithmetic and diagnostics |
| `gdn_gated_rms_norm_ninfer_rows` | ceil(groups/8) x 256 | No shared; existing four-value lane sum and XOR tree; twice the warps per CTA |

The quantizer specializes widths 5120, 6144, and 17408; other widths use
the control. Q/K norm variants admit widths 128 and 256, otherwise the control.
Gated norm replaces the NInfer-style kernel only when the existing gated-norm
schedule admits it. No second flag or schedule override is introduced.

FP8 keeps division by scale, not reciprocal multiplication, and all-zero scale one.
Its positive finite maximum is order-independent. GDN and attention packed pairs
keep even and odd squared-value subtrees separate, reproducing the control's
descending 256-thread reduction in lane zero before broadcasting. FP32 accumulation,
sqrt/division, RoPE BF16 product boundaries, sigmoid BF16 boundary, and every
diagnostic write are preserved. All five candidates require zero bit mismatches;
no relaxed numerical bound is claimed or permitted by the check.

## Operator check

`xtask specialize prefill-small-kernels-check --ptx PATH --device 0 --output NEW_FILE`
compares the five old/new entry pairs on identical deterministic random BF16
inputs for rows 1, 7, 2048. It tests quantizer widths 5120/6144/17408, GDN widths
128/256, attention Q and K layouts and a partial final warp group. Every output,
including FP32 diagnostics and quantizer scales, reports max absolute difference
and bit-mismatch count. Allocations have poisoned 64-byte trailing guards; finite
outputs, intact guards and zero mismatches are required for `all_passed`.
CUDA JIT register/shared/local allocation is included in each case's JSON.

Host tests cover flag parsing and an independent simulation of the packed
even/odd reduction against the control's scalar shared tree.

## Expected effect and limits

The main intended savings are fewer normalization CTAs/barriers and a single
packed read of each FP8 activation. Gate CTA count is eight times smaller;
attention/GDN head CTA count is eight times smaller. Quantization already used
one CTA per row, so its change is packed register reuse and warp maximum reduction,
not a smaller row grid. Gated norm was already warp-oriented; its change only
groups eight instead of four warps per CTA. Actual speedup is unmeasured.

GPU execution, ptxas resources, sanitizer runs, bit-identity qualification, model
quality, and 8K/32K timing are NOT RUN on the local macOS machine without CUDA.
The operator check is the required Carrack gate, not proof of model performance.

## Local validation

All Cargo invocations use the root lane `cargo-slot.sh`, from `lanes/p2-small`.
The host is Apple M4 Max, macOS arm64; NVPTX uses nightly-2026-09-25 and sm_120a.

- `env -u RUSTFLAGS $S fmt --all -- --check`: exit 0.
- `env -u RUSTFLAGS $S clippy -p mesh-specialize --all-targets -- -D warnings`: exit 0.
- `env -u RUSTFLAGS $S clippy -p mesh-specialize --all-targets --target x86_64-unknown-linux-gnu -- -D warnings`: exit 0 after fixing checker visibility and extracting handle resolution from the 201-line constructor.
- `env -u RUSTFLAGS $S clippy -p xtask --all-targets -- -D warnings`: exit 0.
- Targeted `test -p mesh-specialize --lib prefill_small`: exit 0, two tests passed.
- `env -u RUSTFLAGS $S test -p mesh-specialize --lib`: exit 0, 935 passed,
  zero failed, ignored, or filtered out.
- `env RUSTFLAGS=-Ctarget-cpu=sm_120a CARGO_TARGET_DIR=<root>/targets/nvptx-p2-small $S +nightly-2026-09-25 build --manifest-path crates/mesh-specialize/kernels/nvptx/Cargo.toml --target nvptx64-nvidia-cuda -Zbuild-std=core --release`: exit 0.
  Seven pre-existing warnings remain in untouched `fp8_a8_prefill_tma_tiles.rs`
  and `native_mtp_q8_projection/instructions.rs`; none comes from the new files.
  Full-file emitted-PTX search found all five entries and exactly one declaration
  of `prefill_small_fp8_maxima[32]`, at line 11. The three width-specialization
  branches reference that one shared symbol. PTX is under
  `<root>/targets/nvptx-p2-small/nvptx64-nvidia-cuda/release/build/mesh-specialize-nvptx/1e526fb14c0dbc50/out/mesh_specialize_nvptx.ptx`.

## Carrack regression and local-memory fix (lane p2b)

On Carrack (RTX 5090), `MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on` made 8K target
prefill slower, not faster: on/off ratio FP8 CI [1.011, 1.013], BF16 CI
[1.010, 1.012]. The CUDA JIT reported 136 bytes of local memory per thread for
`fp8_quantize_bf16_rows`; ptxas reported 0 spill bytes, so the cause was an
addressable local array rather than register pressure.

Cause: `let mut values = [0_u32; PAIRS]` was written and read as
`values[item as usize]` inside two `while item < pairs / 256` loops. A runtime
index makes LLVM keep the array in a `__local_depot`, so each input pair made a
round trip through local memory. The 34-word K17408 specialization is 136 bytes.
Auditing the other entries found the same pattern in `attention_gate_bf16_rows`,
where `a[i / 2]` and `g[i / 2]` inside `while i < 8` put the two loaded
`[u32; 4]` packs in local memory. `gdn_qk_norm_rows` indexed `qs`/`ks` with a
runtime loop counter, and `load_pairs` filled its array with one too. Their PTX
had no `.local` because LLVM unrolled those loops, but nothing in the source
forced that.

Fix: a `prefill_small_ops::unroll!` macro, the same shape as the one in
`attention_prompt.rs`, expands a loop body once per literal index. The FP8 load/max
and encode loops expand over 0..34 under `if item < PAIRS`, which folds away per
width specialization. The gate's 8-channel loop, the GDN output loop and
`load_pairs` expand over constant indices under the same width guards. Load order,
the `fp32_abs_max` sequence (item ascending, low half then high half), division by
scale, output addresses and every write are unchanged. Outputs should stay bit-identical. `attention_qk_prepare_rows`
and `gdn_gated_rms_norm_ninfer_rows` were already free of local memory and are
unchanged. No new asm site was added.

Emitted-PTX audit (nightly-2026-09-25, sm_120a, target dir `targets/nvptx-p2b`).
Each entry body runs from `.entry <name>` to the next function marker, and
`.local` / `ld.local` / `st.local` / `__local_depot` were counted in it:

| Entry | Before (.local / ld.local / st.local) | After |
| --- | --- | --- |
| `fp8_quantize_bf16_rows` | 32 / 6 / 25, depot present | 0 / 0 / 0 |
| `attention_gate_bf16_rows` | 11 / 2 / 8, depot present | 0 / 0 / 0 |
| `gdn_qk_norm_rows` | 0 / 0 / 0 | 0 / 0 / 0 |
| `attention_qk_prepare_rows` | 0 / 0 / 0 | 0 / 0 / 0 |
| `gdn_gated_rms_norm_ninfer_rows` | 0 / 0 / 0 | 0 / 0 / 0 |

`prefill_small_fp8_maxima[32]` is still declared exactly once. Pending on Carrack:
`prefill-small-kernels-check` must report `resources.local_bytes == 0` for all
five entries and zero bit mismatches. The 8K prefill on/off timing also has to be
repeated. Register counts after unrolling are unmeasured.

Local validation for p2b (run from `lanes/p2b`, in contract order). The fmt check, both
mesh-specialize clippy runs (host and x86_64-unknown-linux-gnu), xtask clippy,
`test -p mesh-specialize --lib` (938 passed) and the NVPTX build into
`targets/nvptx-p2b` all exited 0. The NVPTX build still prints the same seven
warnings in untouched files.

The initial Linux checks exited 101 on those two local defects; neither is
suppressed. The initial PTX monitor expired waiting for the shared slot before
Cargo started. A standalone NVPTX format command recursively formatted existing
sources; that formatting-only diff was removed, leaving the old kernels unchanged.

## 2026-10-24 R1 routing (lane r1-gate)

Measured (RTX 5090, FP8 KV, wiki-32k, 16 chunks x 2048 rows, qwen3_8_27b_nvfp4), flag off -> on:

| Sub-op | Off | On (row kernel) | Decision under the flag |
| --- | --- | --- | --- |
| FP8 quantize | 48.8 ms | 35.1 ms | row kernel `fp8_quantize_bf16_rows` (kept) |
| GDN Q/K norm | 48.8 ms | 11.8 ms | row kernel `gdn_qk_norm_rows` (kept) |
| attention Q/K prepare | 27.5 ms | 28.7 ms (neutral) | original `attention_qk_prepare` |
| attention gate | 25.6 ms (grid 49152) | 90.0 + 6.0 ms (grid 6144) | original `attention_gate_bf16` |
| gated RMS norm | 16.0 ms | 19.0 ms | original `gdn_gated_rms_norm_ninfer` |

`MESH_SPECIALIZE_PREFILL_SMALL_KERNELS=on` now routes only the first two. The other three
sub-ops launch exactly the off-path function, grid and block. The selection table is
`prefill_small::selected`, with a host test over all five sub-ops. Off is unchanged.

Gate: original vs a relaunched rows kernel. The rows kernel gives each thread 8 elements and a
CTA 2048 (grid count/2048 = 6144), so only 6144 CTAs of 256 threads, one 16-byte load per
operand per thread, no loop. The gate also writes four outputs (gated BF16, two F32
diagnostics, a BF16 product), so traffic is dominated by writes (about 2+2+4+2+4 B read/written per
element), identical for both launches. The rows kernel's grid (count/2048) is already 8x narrower than the original's count/256, and a wider relaunch could at best match the original's memory-bound time. NInfer's sigmoid_mul (4.9 ms) is faster because it is in place, caps the grid at 4096 and writes no diagnostics (sigmoid_mul.cu kBlock=256, kMaxGrid=4096, Bf16x8Pack grid-stride). Our contract needs the diagnostics, so no launch geometry reaches 4.9 ms.
With no GPU here to show a relaunch is faster, the original is used. `attention_gate_bf16_rows`
stays compiled and checked but is not selectable.

Expected effect at 32K: ~-13.7 ms (quantize) and ~-37 ms (GDN norm) versus off, plus removal of the
+70 ms gate regression, +3 ms norm and +1.2 ms prepare. Not measured after this change.

Op check: unchanged invocation. It still compares all five old/new pairs, including the three
unselected candidates (so they stay qualified for later use), and the unit test pins which two the
flag selects. GPU NOT RUN.
