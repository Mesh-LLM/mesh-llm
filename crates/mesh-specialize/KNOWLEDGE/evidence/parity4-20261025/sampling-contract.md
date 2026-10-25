# Device-independent sampling arithmetic contract

Date: 2026-10-25. Parent checkpoint: registered arithmetic, local/native tests,
and actual ordinary model sampling are implemented. Both KV formats passed
two fresh-process 16-output seeded replays. Independent real-logit probability
checking passed 64 actual rows with zero observed error. Stochastic native MTP
passed bounded checker and live benchmark replay, including actual rejections
and bonus sampling. Its correctness-first rebuild path is expensive, so efficient
sampling technique parity remains open. The arithmetic contract follows.

## Sources and ownership

- Existing greedy selector: `src/engine/sampling.rs`. It validates finite BF16
  logits and selects the first maximum. It remains untouched.
- Retained pinned parameter contract:
  `/tmp/ninfer-parity-ulw.eusdSw/runtime-tmp/ninfer-runtime/contract/sampling.cpp`.
  The file defines parameter bounds, mode/default resolution, seed default zero,
  and zero top-k resolution to 20. It does not define filter order, RNG sequences,
  speculative acceptance, or live state handling. Those are specified below, not
  claimed as observed NInfer equivalence.
- New implementation: `src/engine/sampling/distribution.rs`.
- Existing `KNOWLEDGE/optimizations/mtp.md` describes positional hidden/state
  alignment and why shortening the KV cursor alone cannot repair GDN state.
  This implementation does not change or certify that runtime.

## Arithmetic and validation

`SamplingParameters::new(temperature, top_k, top_p, min_p, presence, frequency)`
validates parameters once and keeps fields private. Temperature is in `[0,2]`,
resolved top-k in `[1,20]`, top-p/min-p in `[0,1]`, penalties in `[-2,2]`. All float
inputs must be finite. Top-k zero resolves to 20; the active domain is also bounded
by vocabulary size. Seed is a separate explicit `u64` argument to `SequenceRng`.

`Distribution::from_bf16(logits, &parameters, prior_tokens)` checks vocabulary
extent `1..=262144`, every BF16 value, and every history ID before selection.
History counts use checked `u32` increments. History includes the entire prompt
and preceding generated tokens, not the token currently being sampled. For each
token i it computes, in f64:

```text
score[i] = BF16(logits[i]) - presence * (count[i] > 0) - frequency * count[i]
```

The order is penalties, descending score with ascending-ID ties, top-k,
temperature softmax, nucleus top-p, min-p, final normalization. Signed zeros tie.
At temperature zero, choose the lowest-ID penalized maximum and bypass stochastic
filters. At positive temperature use `exp((score - maximum) / temperature)`;
subtract before division so even a subnormal temperature cannot cause `inf-inf`.
At least one maximum has weight one. Very small nonmaximum exponentials can
underflow to zero, but cannot erase all mass.

Nucleus mass is measured over the top-k softmax domain. Keep the smallest sorted
prefix reaching top-p, including the crossing token. Top-p zero keeps the first
token; top-p one keeps the entire top-k domain. Min-p keeps weights greater than
or equal to `min_p * maximum_weight`, intersected with that nucleus prefix.
Its ratio is unchanged by nucleus renormalization. The first token survives even
when both filters are at endpoints.

`Distribution::from_weights(&weights)` also supports independent reference p/q
fixtures. It accepts finite nonnegative mass, rejects empty/oversized/zero-mass
inputs, scales each weight by the maximum, then divides by the bounded sum.
It never forms `1/sum`, which would overflow on subnormal residuals. The private
probabilities are immutable; `probabilities()` exposes the normalized f64 slice
for independent comparison. Selection does not revalidate it.

`Uniform::new(u)` checks finite `[0,1)` input once. `sample(u)` uses a token-ID
ordered inverse CDF with strict upper boundaries. A final positive bucket closes
f64 accumulation roundoff; zero-mass trailing entries are never selected.
Normalization, exponentials, and CDFs retain ordinary f64 rounding limits. They
are not exact real-number arithmetic or a promise of bit-identical platform libm
results. The host algorithm has no device dependency; exact cross-host token
replay near a floating threshold still requires qualification. This design favors
an inspectable reference distribution over GPU throughput.

## RNG and replay

One `SequenceRng` belongs to one sequence. SplitMix64 starts with `state=seed`.
Each draw advances state by `0x9e3779b97f4a7c15` modulo 2^64, then applies:

```text
z = (state XOR (state >> 30)) * 0xbf58476d1ce4e5b9 mod 2^64
z = (z XOR (z >> 27)) * 0x94d049bb133111eb mod 2^64
word = z XOR (z >> 31)
uniform = (word >> 12) / 2^52
```

The conversion constructs the IEEE-754 mantissa rather than rounding a u64 cast.
It yields `[0,1)` exactly on that grid. Seed zero's first two words are
`e220a8397b1dcdaf` and `6e789e6aa1b965f4`. This is an explicit deterministic
pseudorandom contract, not a cryptographic generator or NInfer RNG reproduction.

Ordinary `sample_seeded(&mut rng)` consumes one draw even for greedy point mass.
For speculation consume a fresh proposal draw, then two distinct fresh verification
draws per visited position, including acceptance cases; consume a fresh target
bonus draw only after full acceptance. A caller that pre-generates several drafts
must fix and record that schedule. Do not reuse proposal or acceptance uniforms
for replacements. Same seed, distributions, and draw schedule replay; ordinary
and speculative execution need not emit the same seeded path. Cloning explicitly
checkpoints state, not a source of independent randomness.

## Speculative invariant

`verify(&p, &q, x, acceptance, replacement)` requires x actually drawn from q,
and p/q for the same position, prefix, and token-ID mapping. q must be the actual
post-filter proposal distribution, not guessed logits or target mass. Mismatched
vocabulary length, out-of-range x, and `q[x]=0` are errors. Equal lengths cannot
prove equal token semantics; that obligation remains with the caller.

Accept with `min(1, p[x]/q[x])`. Otherwise return a token drawn with the independent
replacement uniform from normalized `max(0,p-q)`. There is no greedy shortcut.
For exact normalized distributions and independent continuous uniforms:

```text
accepted mass at i = q[i] * min(1, p[i]/q[i]) = min(p[i], q[i])
R = P(reject) = 1 - sum_i min(p[i], q[i]) = sum_i max(0, p[i]-q[i])
replacement mass at i = R * max(0, p[i]-q[i]) / R
total mass at i = min(p[i], q[i]) + max(0, p[i]-q[i]) = p[i]
```

When R is zero, every supported proposal is accepted. A reached rejection with
zero residual is therefore an invariant error, never permission to substitute p,
q, or a greedy token. The implementation errors rather than hiding that condition.
The mathematical proof applies up to f64 representation and the finite RNG grid
in the actual implementation; it is not a claim that finite pseudorandomness is
an exact continuous distribution.

`Verification::Accepted(x)` allows advancing the accepted prefix.
`Verification::Replaced(y)` terminates the draft chain. The caller must discard
its unaccepted suffix. `full_accept_bonus(&target_after_prefix, fresh_uniform)`
samples the target AFTER every accepted proposal, including the updated penalty
history. The helper cannot verify that the caller reached full acceptance.

## Authored evidence and unrun checks

Tests cover hand-computed softmax and penalties; low-ID ties and signed zero;
top-k zero; top-k-renormalized nucleus with crossing-token inclusion; min-p and
endpoint behavior; negative penalties; invalid parameters, uniforms, BF16 NaN/
infinities and history IDs; tiny temperatures, BF16 subnormals/extrema and tiny/
huge finite weights; inverse-CDF boundaries; SplitMix golden words and isolated
seed replay; rejection, missing support, domain mismatch, equal p/q, subnormal
residuals, and full-accept target bonus with updated history.

The marginal test enumerates all 15 three-token distributions with quarter-unit
mass for both p and q. For every one of 225 pairs it enumerates the full Cartesian
product of 4 proposal, 12 acceptance, and 12 replacement midpoint uniforms.
The 12-point grids exactly cover denominators 1, 2, 3, and 4. Each target mass unit
must produce exactly 144 of 576 outcomes. Total: 129,600 deterministic outcomes,
with integer count assertions, no stochastic tolerance or timing dependency.
This is an independent small-domain probability check, not a statistical smoke run.

Parent registered the module and ran all 18 distribution tests, including exact
enumeration of 129,600 outcomes, with exit 0. Host and cross-Linux Clippy passed.
The ordinary stream benchmark now has an explicit JSON sampling request under
`MESH_SPECIALIZE_SAMPLING`; it reads actual full BF16 target logits, maintains
sequence-local prefix penalties and seed state, and resets that state between
warmup and repetitions. Absent configuration keeps existing GPU greedy behavior.
One additional sampler test verifies replay under interleaving and warmup reset.
Phase profiling rejects this request. Native MTP now has a separately qualified
correctness-first serial consumer; see `stochastic-mtp-contract.md`.
The native runtime proof passed two fresh-process model runs for each KV format,
all sixteen sampled outputs replaying exactly. Parameters and actual IDs are in
`runtime-hardware-checkpoint.json`. The independent probability oracle has thirty
combined engine tests passing locally/natively. Its real-logit comparison passed
64 rows with zero observed error. Sanitizers and complete sampling runtime parity
remain unqualified. All arithmetic functions meet the workspace line limit;
real compiler and warning-denying Clippy checks passed.

## Exact integration hooks and remaining work

Registration adds `pub mod distribution;` inside the existing
`src/engine/sampling.rs`. The resulting path is
`mesh_specialize::engine::sampling::distribution` wherever the containing module
is visible. The arithmetic increment itself adds no CUDA dependency or execution
policy. Subsequent runtime integration has separate source and hardware receipts.

The ordinary call sequence is:

```rust,ignore
let parameters = SamplingParameters::new(temperature, top_k, top_p, min_p, presence, frequency)?;
let mut rng = SequenceRng::new(seed); // Once per sequence, not once per token.
let p = Distribution::from_bf16(&logits, &parameters, &history)?;
let token = p.sample_seeded(&mut rng);
```

For each speculative position, retain the actual q used to draw x, obtain p at
the matching target prefix, draw two new uniforms, and call `verify`. A narrower
draft vocabulary must map into the full target vocabulary with zero mass for
unavailable IDs; clipping target p to the draft vocabulary would change the target
distribution. Restore target/draft recurrent state, KV, cursor, hidden rows, and
history together on rejection. Append only accepted tokens and the replacement,
and apply EOS/output limits before further draws or bonus generation. Do not
advance speculative history with a rejected suffix.

Parent qualification must register and compile the module, run its focused tests
and warning-denying Clippy serially, then compare normalized distributions against
an independent f64 oracle on captured real BF16 logits. Cover ordinary seeded
replay under sequence interleaving, all accept/reject positions, full acceptance,
empty chains, different target/draft support, penalty history and rollback, EOS,
and output budgets. Check actual model state after each branch. Device placement
or speculative mode changes require their own state/distribution evidence; this
generic module alone cannot establish live sampling or runtime parity.
