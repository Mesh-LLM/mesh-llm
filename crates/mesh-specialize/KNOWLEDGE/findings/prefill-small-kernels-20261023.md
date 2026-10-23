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

The initial Linux checks exited 101 on those two local defects; neither is
suppressed. The initial PTX monitor expired waiting for the shared slot before
Cargo started. A standalone NVPTX format command recursively formatted existing
sources; that formatting-only diff was removed, leaving the old kernels unchanged.
