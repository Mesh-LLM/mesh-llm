# Independent CPU sampling probability oracle

Date: 2026-10-25. Status: parent registered the independent oracle and ran its
eleven analytic/validation tests. All 30 engine sampling tests passed locally
and natively. Host/cross-Linux warning-denying Clippy passed. The actual sampler
now has an opt-in full-vocabulary probability comparison. Hardware checks passed
all 64 output rows across BF16/FP8 and seeds 42/99. Each row compared all 248,320
probabilities with zero support mismatches and zero observed absolute error.
History grows from 106 to 121 tokens per run. Seed 42 replays the earlier actual
IDs; seed 99 produces different IDs. No NInfer RNG-parity, performance, or complete
runtime claim follows from this checkpoint.

## Files and sources

Implementation: `crates/mesh-specialize/reference/sampling_distribution.rs`.
This evidence note is the only other authored file. No module registration or
existing file is changed.

The contract was read from `src/engine/sampling/distribution.rs`, including its
inline tests, and `src/engine/sampling.rs`. The accompanying
`sampling-contract.md` describes the parameter bounds and filter semantics.
These sources specify the behavior to compare, not an independent confirmation
of NInfer behavior. No external implementation or NInfer source was read or used
to implement this oracle. Revision identity was not queried in this task.

## Callable contract

The standalone Rust source exposes public `Parameters` with public fields
`temperature: f64`, `top_k: usize`, `top_p: f64`, `min_p: f64`,
`presence_penalty: f64`, and `frequency_penalty: f64`, and:

```rust,ignore
pub fn probabilities(
    logits: &[u16],
    history: &[u32],
    parameters: Parameters,
) -> Result<Vec<f64>, String>
```

The output retains one entry per input token ID, including zero probability for
every excluded token. All 248320 actual model logits can be passed without
shortlisting or remapping. Supported vocabulary size is 1..=262144. Every BF16
logit must be finite, including values that cannot reach the shortlist. History
IDs must be in range, and per-token counts use checked u32 increments.

Temperature must be finite in [0,2], top-p/min-p in [0,1], and both penalties in
[-2,2]. Top-k zero resolves to twenty; other accepted values are 1..=20, capped
by vocabulary size. Positive penalties reduce scores; negative penalties reward
repetition. History must contain the exact preceding prompt and accepted/generated
prefix, excluding the current token, rejected suffixes, and future tokens.

## Independence and arithmetic

There are no engine imports or shared helpers, no full vocabulary sort, and no
RNG. BF16 decoding reconstructs the signed significand times a power of two
directly in f64, rather than using the engine's f32 bit reconstruction.

The implementation counts the supplied history, subtracts presence once for seen
tokens and frequency times their counts, then scans all IDs in ascending order.
A small descending list retains at most twenty penalized scores by streaming
insertion. Strict greater-than comparisons place later numerical ties after
earlier IDs, including signed zero, without total-order float ranking.

Temperature zero returns a point mass at the lowest-ID penalized maximum.
Otherwise shifted exponentials are computed after selection, subtracting the
maximum before division even at subnormal temperatures. Nucleus selection finds
the smallest prefix reaching top-p times the top-k mass, including the crossing
token. Top-p zero keeps one token, and top-p one retains the whole shortlist.
Min-p then intersects this prefix using an inclusive weight threshold. The
shifted maximum weight is exactly one. Final normalization sums retained weights
in vocabulary-ID order and divides each output entry separately.

Complexity is O(history length + vocabulary length * resolved top-k). Counts and
output use O(vocabulary length) storage; selection and exponentials use O(top-k).
This is diagnostic CPU work, not a default sampling-path optimization.

## Authored fixtures and limitations

The eleven tests use explicit BF16 bit patterns, analytic exponential ratios,
uniform rational masses, and exact support expectations. They cover logistic
mass at temperature two; later shortlist displacement; low-ID signed-zero ties;
a synthetic 248320-token domain with zero top-k; top-k-relative nucleus mass;
crossing and exact threshold inclusion; min-p equality and intersection; repeated
history with negative penalties; greedy positive penalties; finite BF16 extrema,
subnormals and tiny temperatures; invalid extents/history; nonfinite tail logits
even in greedy mode; and each floating parameter's bounds plus invalid top-k.
The synthetic full-domain fixture is not captured model-logit evidence.

Source review checked the callable interface, independent selection, validation,
and the 350-line source budget. The patch tool applied Rust formatting. No Cargo,
build, tests, GPU, SSH, service, child task, or commit operation was run. Compiler
diagnostics and Clippy were not run. GPU architecture, driver, clocks, measured
runtime, and model recipe are not applicable to this source-only deliverable.

Ordinary f64 exp, underflow, and summation rounding remain. Final normalization's
ID-order sum can differ by rounding from ranked-order operations; no bit-exact
cross-platform libm guarantee is intended. Boundary comparisons deliberately use
the specified inclusive f64 thresholds. Count-overflow handling is authored but
not exercised by a multi-billion-token fixture. This oracle does not test random
draw schedules, speculative residual sampling, rollback, EOS, or state alignment.

## Parent-owned integration

Register the reference only in the parent's opt-in live-sampler verification
diagnostic. At the same sampling position, pass the complete actual BF16 logit
buffer, the exact history, and identical unresolved parameter values. Compare
every returned entry against the engine probabilities in common token-ID space;
report support mismatches separately from probability error and record numerical
tolerance. Do not silently compare a top-logit slice or a differently conditioned
prefix. Do not enable oracle allocation or traversal on the default path.

The parent owns registration, compilation, test execution, and real-logit parity
evidence. This change supplies the callable reference and authored fixtures only.
