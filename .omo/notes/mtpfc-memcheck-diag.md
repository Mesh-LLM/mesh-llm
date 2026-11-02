# mtpfc graph-memcheck boundary failure: diagnosis

Verdict: **not an mtpfc defect.** The deviating state was produced before any
native MTP kernel, `native_mtp_q8_fc_mma` included, had run in the process. No
fix patch is delivered. `mtpfc-fixed.patch` and `mtpfcfix-run.sh` were
deliberately not written. Instead, `mtpfc-memcheck-repro.sh` reproduces the case
with the MTP FC off.

Evidence was read from Carrack and is retained under
`.omo/notes/mtpfc-memcheck-diag/`: `omo-evidence.py`/`.txt`,
`mma-bounds.py`/`.txt` and `repro-script-lint.log`. GPU0 was not used.

## 1. What the check compares

- `prefill_boundary_check.rs:266-267` runs two trials in one process: first
  `run` (chunk head on every chunk), then `skip` (head only on the final chunk).
  The stream and the draft `Model` are built once, before both trials
  (`prefill_boundary_check/mod.rs:38-39`).
- `compare.rs:562` zips run and skip boundaries, and `boundary_equal`
  (`compare.rs:319-325`) byte-compares the target state, the draft state, the
  hidden rows, the logits and the body entries. There is no external reference:
  the reference for `run` is `skip`.
- `defined_ranges` (`compare.rs:130-172`) gives `*.gdn.recurrent` its full
  region length. Each 3 MiB layer-62 recurrent plane is compared in full.
- The snapshot is taken at `check.chunk(...)` (`prefill.rs:175`) right after
  each target chunk, after `stream.drain()` (`capture.rs:173`).
- The failure is reported at the first differing boundary, which is
  **boundary 0**: target chunk 0, rows 0..2047.

## 2. Where the deviation is (failing `auto-memcheck/case-0000.json`)

Boundary-0 digests from all 16 trials across the 8 runs:

| run | run-trial hidden / L62.rec | skip-trial hidden / L62.rec |
| --- | --- | --- |
| mtpfc auto-synccheck, auto-racecheck, off-synccheck, off-racecheck, off-memcheck | dc7b473d88c9 / 3c354aedf9b1 | same |
| vattn auto-synccheck, auto-memcheck | dc7b473d88c9 / 3c354aedf9b1 | same |
| **mtpfc auto-memcheck** | **254008cf2bf5 / 5b41d2967c58** | dc7b473d88c9 / 3c354aedf9b1 |

- **15 of the 16 trials match bitwise.** The one outlier is the first trial of
  the auto-memcheck process. Its own `skip` trial reproduces the reference.
  Every run, including the failing one, emitted the same 16 speculative IDs
  (`ids16=True`).
- **The body dispatch is identical.** 1082 entries, the same in run and skip and
  in `off-memcheck`. Graph mode cannot matter for this chunk because the decode
  graph is M=1 only (`decode_graph.rs:151`). The prefill body is eager in both
  modes.
- **The deviation is contained.** Only 3 of 128 target regions differ:
  `layers.62.gdn.recurrent`, `layers.63.attention.k` and `layers.63.attention.v`.
  `layers.62.gdn.history` is equal, and layers 0..61 are bitwise equal.
- **It starts at a GDN chunk edge.** Hidden rows 0..303 are equal and rows
  304..2047 differ. Row 304 is GDN 16-row chunk 19 exactly. The layer-63 KV
  differs from row 304 too.
- **Some heads are untouched.** 14 of the 48 L62 value heads are bitwise equal.
  Others differ partially or almost fully.
- **The perturbation is small.** Up to 6.1e-4 absolute against values up to
  3.87, with no NaN.

Reading these together: layer 62's input was intact. Its conv history is equal
and every earlier layer is equal. A per-head, per-chunk perturbation then arose
inside layer 62's GDN chunked path (`gdn_chunk_ninfer_prepare_fused` /
`gdn_chunk_ninfer_recurrence` / gating) from chunk 19 onward. It propagated
through the residual into layer 63 for rows >= 304. A foreign store would most
likely leave arbitrary bits, not a small finite perturbation that starts on a
chunk boundary, spares whole heads, and recurs neither in the same process nor
in 15 other trials.

## 3. Can mtpfc reach this state? No

1. **It is not executed yet.** The draft prefill runs only in
   `speculate -> initialize_draft` (`decode.rs:313`), after both target chunks.
   The case is `path: fresh`, which means no retained priming and no fused draft
   prefill (`execution.rs:181-190`, `Path::fused/retained`). `Model::new` only
   uploads RoPE tables. Boundary 0 of the first trial contains no `native_mtp*`
   entry, so no MMA FC launch had happened in the process when the deviating
   snapshot was taken. Nothing from mtpfc can write into the target arena
   before it runs.
2. **It does not alias target state.** The FC output is a fresh
   `Buffer::new(tokens*5120*2)` (`native_mtp_q8_fc_operator/launch.rs:267`), not
   an arena or workspace slice. The target recurrent state lives in the session
   arena, which is poisoned to 0xa5 and then initialized
   (`prefill.rs:72`, `resident_state.rs:84-92`).
3. **Store bounds match C8.** The MMA epilogue masks every store with
   `if token < operands.tokens` (mtpfc.patch:402). Input loads use zero-fill
   cp.async with a clamped source (`:287-293`). Codes and scales are full fixed
   planes. C8 clamps each five-token window with `.min(5)` and returns early
   (`native_mtp_q8_sliced_k_fc.rs:133-145`). A host replay of the kernel's
   address arithmetic (`mma-bounds.txt`, T=1/49/128/2047/2048) gives **0
   out-of-extent stores and exactly one writer per output element**. The final
   load index stays within the input, codes and scales extents. A 2049-token
   prompt goes to the draft prefill as 2048-row chunks plus a tail. The
   schedule admits the MMA only at 49..=2048 rows (`:188`), and smaller tails
   use C4/C8.
4. **The PTX is the same where it matters.** The mtpfc and vattn bundles have
   the same 23 kernels in the target body. Five of them differ only in
   `$L__BB` label numbering and the loop comments that cite it, which follows
   from the one extra entry (`omo-evidence.txt` section 3). The only added entry
   is `native_mtp_q8_fc_mma`.

No PTX or bounds mechanism ties this to the candidate. The evidence identifies a
pre-existing, nondeterministic deviation in the target prefill under memcheck,
in or upstream of the layer-62 GDN chunk kernels. Possible causes are a
memcheck-exposed race or uninitialized read in a target body kernel, or a
transient device fault. The kernel log for 04:45-05:40 shows no Xid. The
existing data cannot tell these apart.

## 4. Claims not established from existing data

- That the same failure occurs with the MTP FC off. The failure is 1 in 16
  trials, so the existing vattn and FC-off memcheck passes do not exclude it.
  `mtpfc-memcheck-repro.sh` checks this directly.
- The exact faulting kernel.

## 5. Parent GPU script

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/mtpfc-repro-UNIQUE REPS=4 \
  bash .omo/notes/mtpfc-memcheck-repro.sh
```

It takes `/tmp/mesh-specialize-gpu0.lock`, requires a new absolute
`EVIDENCE_ROOT`, and sets DECODE/VERIFY_GRAPH=auto to match the failing row. It
then runs:

- REPS rotating memcheck triples: mtpfc bundle with FC=mma, mtpfc bundle with
  FC off, and the vattn bundle.
- initcheck with the FC on and off.
- racecheck filtered to the `gdn_` and `fp8_a8_` kernels.

It classifies every trial's boundary-0 hidden and L62 digests against the
reference (`dc7b473d88c9` / `3c354aedf9b1`). The final line is
`REPRO_DONE boundary0_deviations_total=N with_mtp_fc_off=M`. M > 0 proves the
failure is independent of the FC. initcheck or racecheck hits on `gdn_*` would
name the kernel. `bash -n` and ShellCheck pass (`repro-script-lint.log`).

Recommendation: do not hold MTP FC promotion on this row. Run the repro script,
and track the target-prefill deviation as a separate target-side issue.
