# GDN small-row sliced-K qualification

Status: incomplete. Candidate `61d5e2a4f1` adds GDN QKV/Z sliced-K routing
at 6 through 10 rows. Control `1e9a90fd20` already contains the preceding
sliced-K promotion but does not route these GDN shapes. Both arms explicitly
enable `MESH_SPECIALIZE_FP8_PREFILL_SLICED`.

## Artifact scope

Both bundles were rebuilt serially from their archived revisions. Host tools
use `just specialize-tools-build`. Carrack has the pinned nightly binaries but
no `rustup` executable, so the PTX build uses the installed
`nightly-2026-09-25` binaries through `just with-lld`, followed by all launch-bound
transformations in `just/specialize.just`, including the w16 SwiGLU
`.maxntid 512, 1, 1` and `.maxnreg 128` directives.

The older remote bundle helper omitted those w16 directives. Historical
measurements from that helper are not measurements of these rebuilt artifacts.
Each new bundle has a verified `SHA256SUMS`; the quality evidence root also
records checksums for the comparator, streams, and NInfer reference.
The two frozen `probes.ptx` files compare byte-identical. Both contain the w16
`.maxntid 512, 1, 1` and `.maxnreg 128` directives. The comparison therefore
changes host routing, not device code or launch-bound preparation between arms.

## Completed quality result

Evidence root: `/data/parity4-evidence-20261025/gdn-quality-recipe-61d5e2a4f1`.
Receipt: `r9-comparison.json`. Runner: `inputs/gdn-sliced-quality.sh` under the
owned Carrack parity workspace. Scoring uses FP8 KV, decode score mode,
9-row forward chunks, context 512, stride 256, and 49,148 scored tokens.

| Measure | Result |
| --- | --- |
| Control mean NLL | 1.6143529985647311 |
| Candidate mean NLL | 1.6142436885320754 |
| Relative NLL change | -0.0067711% |
| NLL against NInfer reference | -0.408149% |
| Independent full-logit repeat | PASS |
| Targets losing more than 2 nats | 1 of 49,148 |
| Comparator verdict | PASS |

The runner separately enforces NLL increase at most 0.001 (0.1%), rather than
relying on the comparator's default overall threshold of 0.005. The NInfer
comparison report explicitly leaves logical weight and tokenizer-ID equivalence
unverified; its NLL result does not establish the final parity semantic gate.

The six-row result (`r6-comparison.json`) also passes: control mean NLL
1.614469734896055, candidate 1.6146502303906654, relative increase 0.0111799%,
and independent full-logit repeatability true. Eight- and ten-row results remain
pending.

## Pending checks

- Quality at forward rows 8 and 10, each with an independent repeat.
- Full-width operator oracle: K=5120, N=10240 and 6144, rows 6 through 10.
  The expanded harness passes formatting, Cargo check, warning-denying Clippy,
  library tests, and the tool build. GPU execution is queued; tolerances are
  unchanged.
- Memcheck, synccheck, and racecheck at every newly admitted row count, requiring
  nonzero instrumentation of `fp8_a16_sliced_t16_w4s1` in each tool run.
- Three alternating timing pairs in BF16 and FP8 KV at rows 5 through 11.
  Rows 5 and 11 are unchanged-routing controls and must preserve output IDs.
- Producer-transition route and repeatability checks for default, separate GDN,
  verify fusion off, fused quant off, legacy fused norm, and sliced-disabled
  configurations. These are not independent numerical proofs or poisoned
  producer-output tests.

The runs share the exclusive GPU0 lock. None of these bounded checks replaces
the 406-row qualification, 35-cell seven-pair matrix, technique evidence, or
final cleanup contract.

Repository-wide `just no-console-print` remains failing on unchanged archived
`selected-recurrence-reference-20261017/originals/main.rs` lines 78, 266, and 284.
The archive was not edited to make the guard pass. Local macOS tool linking also
reported deployment-target warnings for 26.0 objects against minimum 11.0.
