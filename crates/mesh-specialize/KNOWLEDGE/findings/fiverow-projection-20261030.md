# Five-row segmented FP8 projections (`MESH_SPECIALIZE_FIVEROW_PROJ`)

Date 2026-10-30. Base HEAD `f001625a15851426fe10176d58c9947f4cede576`. Device for
the source measurements: RTX 5090 (SM120, 170 SMs, 102,400 B shared and 65,536
registers per SM, 48 warps per SM). Toolchain: nightly-2026-09-25, ptxas from
`/opt/cuda/bin` on Carrack. Classification: **EXACT**. GPU: **NOT RUN** (parent
queues `.omo/notes/fiverow-run.sh`).

## Gap being closed

These numbers cover five-row verify rounds only (`.omo/notes/tail-count.txt`):

| Site | Ours | NInfer |
| --- | --- | --- |
| GDN QKV/Z per layer | `fp8_a16_small_t_w16s1_pair` 53.79 us (p10-p90 53.31-54.11) | `fp8_a16_sliced_k_mma_kernel` segmented `<10240,6144>` 52.79 us (52.29-53.28) |
| Attention QKV per layer | `w16s1` 39.31 + `w16s1_pair` 8.84 = 48.15 us, two launches | segmented `<6144,1024,6144,1024>` 46.72 us, one launch |

## Per-call explanation (GDN, 1.0 us)

The launch columns come from the immutable nsys sqlite (`CUPTI_ACTIVITY_KIND_KERNEL`
joined with `StringIds`). Query: `.omo/notes/fiverow-gates/launchcfg.sh`. Output:
`launchcfg.txt`.

| | Ours `w16s1_pair` | NInfer `<4,16,7,ca,cg,PaddedZero,1>` |
| --- | --- | --- |
| grid / block | 1024 / 512 | 1024 / 128 |
| registers / static shared | 40 / 32,768 B | 64 / 12,288 B |
| K warps, K per group | 16, 1024 (5 groups) | 4, 256 (20 groups) |
| pipeline stages | 1 | 1 (the 7 is `MinBlocksPerSm`) |
| token tile | 8 (one n8 MMA) | 16 (two n8 MMAs, second all zero at T5) |
| per-output chain | 16 slices x 20 MMAs, 16-way pairwise reduction | 4 slices x 80 MMAs, 4-way reduction |
| bytes per CTA | 81,920 code + 51,200 live activation | same |
| resident CTAs per SM | 3 (threads 1536/512, shared 3 x 33 KiB) | 7 (`__launch_bounds__(128, 7)`; shared 7 x 13 KiB) |
| waves for 1024 CTAs on 170 SMs | 1024 / 510 = 2 full waves + 4 CTAs | 1024 / 1190 = one wave |

Both kernels read the same 80 MiB of FP8 codes. That is 46.8 us at the 1.79 TB/s
bandwidth nsys reports, so both run at 87-89% of DRAM bandwidth. The bytes,
arithmetic, and pipeline depth are the same. What differs is residency. NInfer's
min-blocks bound keeps all 1024 tiles resident at once, and memory stays busy until
the last tile finishes. Our 512-thread CTA fits only three per SM. That leaves two
full waves and a 4-CTA third wave, with a drain at each wave boundary.

NInfer's per-output reduction order is W4. A faithful W4 port is therefore CHANGED.
That port is the rejected `fp8_a16_gdn_t16_w4s7`, which misread the template's 7 as
a stage count and allocated 86,016 B of shared memory. It is not repeated here.

The attention gap has the same occupancy cause in a different shape. `w16s1` at 768
CTAs is 1.5 waves. The separate 128-CTA `k`+`v` pair launch adds a second drain and
a launch boundary. NInfer runs one 896-CTA wave.

## Change (EXACT)

`kernels/nvptx/a16_verify/fp8_w4v16.rs::fp8_a16_small_t_w4v16_segments` uses
NInfer's 128-thread, 16-row CTA with one 256-wide K stage. Each of the four physical
warps holds four `[f32; 4]` accumulators. Step `4g + q` stages K
`[g*1024 + q*256, +256)`, so physical warp `w` computes the slice
`g*1024 + (4q + w)*64`. That slice belongs to `w16s1` warp `v = 4q + w` in group
`g`, and it is accumulated into accumulator `q` in ascending group and k-step order.
The sixteen accumulators therefore reproduce the `w16s1` MMA chains operand for
operand.

The reduction stores all sixteen into the aliased partial plane. Warp zero then forms
`(s0+s1) + (s2+s3) + ... + (s14+s15)` left to right, which is the
`common::reduce::<16>` order. Scale, BF16 RNE, and the FP32 raw plane reuse the same
`mul.rn`/store sequence. The entry takes up to three segments, so GDN (`qkv`, `z`)
and attention (`q`+gate, `k`, `v`) each become one launch.

| Resource (ptxas sm_120a) | Value |
| --- | --- |
| registers / stack / spills | 64 / 0 / 0 |
| shared | 8,192 B static (one stage: 4,096 code + 4,096 activation; partials alias it) |
| residency | 8 CTAs per SM by registers, so 1,360 slots: one wave for 1024 and 896 tiles |

The host side is `stream_forward/verify_schedule/fiverow.rs` and
`kernels/verify_fiverow_projection.rs`. Default is off; `on` is admitted only for
non-canonical `ninfer` verify with FP8 at T5 and K5120, and only for the exact
segment sets `[10240,6144]` and `[12288,1024,1024]`. Every segment must be the
`Fp8W16S1` selection it replaces. The launch is declined when the GDN T16 or
attention W4 CHANGED overrides would have taken it. The W4 clause was dropped when
the rejected W4 selector was removed (refactor(mesh-specialize): remove rejected FP8 W4
attention-input selector); the GDN T16 clause remains.

The plan widens the later segments' output lifetimes (`gdn.z.*`, `attn.{k,v}.*`) so
they start at the first segment's step. Unit tests cover non-aliasing at rows
2/5/16/512 and rejection before mutation.

The execution report adds `verify_schedule.fiverow_projection` with requested,
resolved, `gdn_enqueues`, `attention_enqueues`, and resources. `on` lowers
`selected_fp8_w16s1` and `fp8_pair.launches` by the replaced launches.

## Operator check

`xtask specialize fiverow-projection-check --ptx P --device 0 --output NEW` runs 48
cases. It covers the GDN and attention segment sets at T 1, 2, 3, 4, 5, 8, plus
small multi-segment shapes `{48,32,16}`, `{16}`, `{32,16}`, `{16,16,16}` at
K 1024/2048/5120 and T 1/5/8.

The gate requires, for every segment, zero BF16 and FP32 word mismatches against:

- `fp8_a16_small_t_w16s1`
- `fp8_a16_small_t_w16s1_pair` on the dispatched pairs
- a second poisoned candidate launch

It also requires:

- FP64 oracle error within the unchanged W16 bound
- finite outputs
- BF16 equal to RNE of raw
- intact guards and no unwritten words

The check also records synthetic standalone event timing, current launches against
the segmented launch: 7 alternating pairs x 32 launches. That timing is not model
throughput.

## Offline gates (helper, CPU only)

All gates ran on Carrack in a fresh `git archive` of HEAD at
`RT/helper-fiverow/` plus this patch. Logs are in `RT/helper-fiverow-gates/`:

- `cargo fmt --all --check` passed.
- Device rustfmt passed.
- `just with-lld cargo test -p mesh-specialize --lib`: 1832 passed, 1 ignored.
- clippy with `-D warnings` passed.
- The release `xtask` build passed.
- The NVPTX build used the `inputs/headbundle2.sh` recipe and perl constraints.
- `parity-ptx` export passed.
- `ptxas -v` on the transformed PTX passed, with zero stack and spill for the
  candidate, `w16s1`, and `w16s1_pair`.

## Limitations

- GPU not run: no operator result, timing, sanitizer, or model identity yet.
- The one-wave residency argument predicts the gain but has not measured it. Per-CTA
  latency is longer, because 20 sequential single-stage steps run on 4 warps instead
  of 5 steps on 16, and that cost may offset it. The parent's seven alternating
  pairs decide.
- The T 2..4 tails still use SIMT (`simt_fp8`); they are out of scope.
