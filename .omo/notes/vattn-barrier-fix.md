# BF16 grouped verify attention: divergent-barrier fix

Applies on top of `.omo/notes/vattn.patch`. `.omo/notes/vattn-fixed.patch` is
the full patch against local HEAD `f001625a15851426fe10176d58c9947f4cede576`:
vattn.patch, plus this fix, plus the KNOWLEDGE update. Only one function
changes: `shared_scores` in
`crates/mesh-specialize/kernels/nvptx/attention_split_mma.rs`. Both entries
share it.

## Symptom

`/data/parity4-evidence-20261025/vattn-san-20261030/auto-synccheck.log`
ends with `ERROR SUMMARY: 6016 errors`: 100 printed and 5916 not printed.
Every printed error reads `Barrier error detected. Divergent thread(s) in
block. at attention_split_fine_bf16_mma_position+0x2d30`, for example on
threads (0,0,0), (1,0,0) and so on in block (0,0,0). They were launched by
`cuGraphLaunch` from `forward_verify_graph`. When this note was written, the
eager (`off-*`) logs were not in that directory, and the racecheck log held
only the banner.

## Root cause (SASS and source)

`cuobjdump -sass -fun attention_split_fine_bf16_mma_position
RT/helper-vattn-gates/probes.cubin`: the function has only these
barriers:

| Offset | Instruction | Source |
| --- | --- | --- |
| 0x0e60 | `BAR.SYNC 0` | after the Q stage in `compute` |
| 0x1f40 | `BAR.SYNC 0` | after the K/V stage in the tile loop |
| 0x26b0 | `BAR.SYNC 0` | `shared_scores`, first barrier (QK reads done) |
| 0x2870 | `@P4 BAR.SYNC 0` | `shared_scores`, second barrier, **consumer copy** |
| 0x2d30 | `@!P4 BAR.SYNC 0` | `shared_scores`, second barrier, **producer copy** |
| 0x43c0 | `BAR.SYNC 0` | loop-end barrier after PV |

`P4 = ISETP.NE.U32 R178, RZ` (0x19f0), which means `half != 0`, so it is set
on warps 2 and 3. Inside the reconvergence region `BSSY B0, 0x31f0`, consumer
warps run `@P4 BAR.SYNC` at 0x2870 and then `@P4 LDS.128` (the score loads).
Producer warps (warps 0 and 1, threads 0..63) run their score stores and the
softmax row max, then `@!P4 BAR.SYNC` at 0x2d30. The PTX shows the source
pattern:

```
$L__BB40_33:  bar.sync 0;            // first barrier
              @!%p40 bra $L__BB40_34;
              bar.sync 0; ld.shared.b32 ...   // half != 0 arm
              bra.uni $L__BB40_36;
$L__BB40_34:  st.shared.b32 ...; bar.sync 0;  // half == 0 arm
```

The source wrapped the stores in `if g.half == 0 { store }` and the loads
in `if g.half != 0 { load }`, with one `ops::barrier()` between them. LLVM
merged the two conditions on the same predicate and tail-duplicated that
barrier into both arms. Each warp still reaches barrier 0 once per tile, so
the hardware count matches, but the two halves of the CTA arrive at
different barrier instructions. synccheck reports this as divergent. The
errors point at 0x2d30, the producer copy, on threads 0.., the producer
warps. The by-value entry `attention_split_fine_bf16_mma` has the identical
pair (`@P4` at 0x2860, `@!P4` at 0x2d20) and was simply not exercised under
graph synccheck. This matches the LLVM behavior already documented in
`embedding_norm.rs` and `embedding_norm_fp8.rs`.

The cause is not an early return. Every exit before the barriers depends
only on kernel arguments, the device `position` and `blockIdx` (`dispatch`
checks, `slots < active`, `split >= active`), so the whole CTA takes it.
The tile-loop trip count `begin..end` is also uniform across the CTA.

## Fix

```rust
let offset = kbuf + (g.mtile * 32 + g.lane) * 64;
let store = offset + g.half * 4096;
// every warp: 16 x st.shared.b32 [store + 4*i], result[i]
ops::barrier();
// every warp: 16 x ld.shared.b32 result[i], [offset + 4*i]
```

No branch encloses a barrier now. Producers (half 0) store their QK
fragments to the same published offset as before (bytes 0..4095 of the
retired K tile). Consumers (half 1) store their still-zero registers to
bytes 4096..8191 of the same tile. That range is disjoint from the producer
words and nobody reads it. The next tile's `stage_tile` overwrites the whole
K tile only after the loop-end barrier. After the second barrier, every warp
reloads the producer words at `offset`.

Fixed SASS (`helper-vattnfix-gates/attention_split_fine_bf16_mma{,_position}.sass`):
both entries have exactly five barriers, all unpredicated: 0x0e50, 0x1f30,
0x26a0, 0x2850 and 0x43b0 in the position entry, and 0x0e40, 0x1f20, 0x2690,
0x2840 and 0x43a0 in the by-value entry. Neither has a `@P BAR`.

## Why arithmetic is unchanged

- The QK computation, its operands and its MMA order are untouched.
- Consumers previously took their scores from `ld.shared.b32` of the
  producer's `st.shared.b32` words. They still do, at the same address.
- Producers previously used their QK registers directly. They now use an
  `st.shared.b32`/`ld.shared.b32` round-trip of the same 32-bit
  `f32::to_bits` pattern, which is an exact copy. Barriers order the shared
  traffic: the K tile is retired after the first barrier, the producer words
  are written before the second, and nobody overwrites them before the
  loop-end barrier.
- Softmax, the PV MMAs, the split partition, the record stores and the merge
  are untouched.

The outputs for every live row are therefore bitwise identical to the first
candidate. `vattnfix-run.sh` checks this end to end: three alternating old
and fixed pairs (both `MMA=on`, BF16 MTP4, pg19-8k, 256 outputs) must
produce identical generated IDs.

## Resources and gates

The gates ran in the fresh `git archive HEAD` at `RT/helper-vattnfix`, with
vattn.patch, the fix and the KNOWLEDGE update applied. They used
`CARGO_TARGET_DIR=RT/tmp/target-vattnfix` under
`flock /tmp/mesh-specialize-build.lock`, through
`RT/helper-vattnfix-build.sh` (copied here as `vattnfix-build.sh`). Logs are
in `RT/helper-vattnfix-gates/` and are mirrored in `.omo/notes/vattnfix-gates/`.

- `cargo fmt --all --check`: PASS, with an empty log.
- `just with-lld cargo test -p mesh-specialize --lib`: PASS. 1830 passed,
  0 failed, 1 pre-existing ignored test.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`: PASS.
- `just with-lld cargo build --release -p xtask`: PASS.
- PTX build with the `headbundle2.sh` recipe and maxnreg caps: PASS.
- `ptxas -arch=sm_120a -v --warn-on-spills` writes `probes.cubin`: PASS.

| Entry | Registers before -> after | Shared | Stack | Spill st/ld |
| --- | ---: | ---: | ---: | ---: |
| `attention_split_fine_bf16_mma` | 207 -> 208 | 49152 | 0 | 0 / 0 |
| `attention_split_fine_bf16_mma_position` | 207 -> 208 | 49152 | 0 | 0 / 0 |
| `fp8_kv_verify_v2_merge` | 40 -> 40 | 2048 | 0 | 0 / 0 |

The extra register comes from the consumers' unconditional store/load. It
does not change occupancy, because two 128-thread CTAs per SM are still
bounded by the 48 KiB of static shared memory and 208 x 128 registers fit
within the per-SM file. The count of other kernels with spill warnings is
unchanged (5 before, 5 after).

The new bundle is `RT/helper-vattnfix-gates/{xtask,probes.ptx,probes.cubin}`,
listed in that directory's SHA256SUMS:
xtask `0124ee0a...`, probes.ptx `3c0eb023...`, probes.cubin `3d87a9b3...`.

`vattn-fixed.patch` applies with `patch -p1` to `git archive HEAD` and
reproduces the gated tree byte for byte (checked with `diff -r`).

GPU0 was not touched. Not yet run: sanitizers on the new bundle, the
operator check, and the ID-identity pairs. They are queued in
`.omo/notes/vattnfix-run.sh`, which writes `VSAN PASS|FAIL ...` lines,
`VATTNFIX_IDS_IDENTICAL` and `VATTNFIX_PASS` under `EVIDENCE_ROOT`.
Verify-path NLL <= +0.1% is still a separate promotion gate.
