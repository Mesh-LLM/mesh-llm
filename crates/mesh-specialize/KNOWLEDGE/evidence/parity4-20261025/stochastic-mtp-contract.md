# Actual CUDA stochastic native MTP diagnostic

Date: 2026-10-25. Parent checkpoint: registered actual driver and optional real
boundary-checker consumer compile under warning-denying cross-Linux Clippy.
Parent supplied the exact resident proposal-map accessor and constructs a
host-selection draft. Nine mapped-distribution/acceptance tests pass natively.
The native diagnostic bundle passed canonical tests, both warning-denying Clippy
gates, and release build. Hardware proof passed BF16/FP8 at depths one/four with
16 actual outputs and exact same-seed replay. Every case exercised a real
rejection/replacement and full-accept bonuses. Target consumed 24 actual rows;
depth one used eight proposal draws and sixteen verification draws, depth four
twelve and twenty-four. Fresh shifted-teacher rebuilds and host logit downloads
are positively counted. This is the bounded actual diagnostic, not a fast
speculative implementation. The benchmark now routes an
explicit sampling request plus `MESH_SPECIALIZE_SPECULATION=mtp1|mtp4` to this
actual driver. Graphs, EOS stopping, and raw-v2 greedy timing remain rejected for
this correctness diagnostic. Its separately built benchmark consumer passed all
four 106-token BF16/FP8 depth-one/four cases with two repetitions each. All
sixteen output IDs and round traces replay exactly; every request consumed 121
target rows. Depth one exercised two rejections and depth four six, with positive
draft rebuild and actual proposal-logit readback counts. The intentionally
expensive rebuild path is not claimed to match NInfer performance.
No stochastic runtime parity or performance result is claimed. The source
contract below supersedes the earlier private-map blocker.

## Callable integration

The module exposes a small typed request to keep the entry below the argument
lint limit:

```rust,ignore
pub(super) struct Request<'a> {
    pub(super) config: &'a DecoderConfig,
    pub(super) prompt: &'a [u32],
    pub(super) outputs: usize,
    pub(super) depth: usize,
    pub(super) sampling: &'a sampling_request::Request,
}

pub(super) fn run<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    draft: &resident_native_mtp_forward::Model<'_, 'ctx>,
    request: &Request<'_>,
) -> Result<serde_json::Value>
```

Parent owns module registration and a parent-module wrapper if callers outside
`stream_forward` need visibility. Construct the draft with
`Model::with_host_selection()` and construct the stream with both decode and
verify graphs disabled. `run` rejects graph-bearing streams and missing/full-size
host logits, rather than silently selecting GPU greedy proposals. The parent's
optional boundary-checker hook is not added here. No further method request is
needed by this implementation.

### Actual interface consumers

- `Model::proposal_tokens()` supplies the exact resident draft's map, resolved
  through `ProposalTokenMap::target_id` and checked for injectivity and extent.
- `StreamForward::forward(&[id], session, true)` supplies actual eager M=1 target
  logits for every prompt and generated input row. `export_hidden(0, 1)` copies
  the corresponding completed raw target residual before arena reuse.
- `Model::target_hidden` applies the target norm to each exported true residual.
  These normalized true rows are retained in prefix order for reconstruction.
- `resident_mtp::Session::new`, `Model::forward_hidden`, and `Model::forward`
  create fresh draft KV, replay shifted teacher rows, and return actual native
  proposal logits/hidden. Recursive `forward` takes the previous native draft
  hidden directly, matching the existing host recursion contract.
- `ResidentState::new_with_format` and `Cursor::new` construct target state using
  the stream's actual `SessionVFormat`, including an FP8 target's storage format.
- Existing `Distribution` and `SequenceRng` provide target sampling,
  normalization, acceptance/residual verification, bonus draws, and sequence-local
  deterministic randomness. Existing `drain_chain_context` retires all streams.

## Admission and state invariants

Output count is 2..=256, depth is 1 or 4, prompt length is 1..=32767, and every
prompt token must lie in the 248320-ID target vocabulary. Target hidden width
must be 5120. Capacity reservation is checked arithmetic for
`prompt.len() + outputs + depth + 1`, bounded by config capacity and the stream's
RoPE positions. This conservative reservation can reject a request that a more
tightly allocated implementation could execute. The actual native model also
checks its session layout, capacity, ownership, and row extents on each forward.
No unchecked native-capacity getter is inferred from config alone.

Every target forward is one row, including prompt prefill. No multirow verify,
GDN fold, target snapshot restoration, graph replay, or target cursor rewind is
used. At a round boundary, `history` contains the prompt and all emitted IDs,
including exactly one unconsumed pending token. Target cursor and retained true
hidden count both equal `history.len() - 1`. Rejected proposals are never passed
to a target forward. The final emitted token remains pending by design.

Initial target p is built after consuming the prompt, with prompt-only penalty
history, and samples the first emitted token. A proposal round reserves space
for one residual replacement or full-accept bonus. If only one output remains,
the empty proposal chain consumes pending and draws the next target token without
allocating a draft. In particular, a two-output request contains no draft forward;
use at least three outputs to exercise a proposal, and at least six to permit a
four-proposal round. EOS is an ordinary token in this fixed-output diagnostic.

## True-hidden reconstruction and shifted alignment

Every nonempty proposal round creates a fresh native draft session. If consumed
target IDs are `c[0..n]` and pending is `b`, draft teacher row i uses true target
hidden `h[i]` and token `c[i+1]`. Its last row uses `h[n-1]` and `b`. Thus the
teacher token sequence is `[c[1], ..., c[n-1], b]`, exactly the existing
`resident_speculation::shifted_prompt` alignment. Nonfinal reconstruction rows
call one-row `forward_hidden`, skipping the proposal head. The final row calls
one-row `forward` and retains native hidden plus all 131072 proposal logits.

The driver samples and verifies proposals sequentially. After an acceptance,
when another proposal is needed, recursive native `forward` consumes that sampled
token and the previous native draft hidden. It does not substitute true target
hidden mid-chain. After rejection, recursion stops immediately; no unvisited
proposal draws or future target rows exist. The entire draft session and output
are retired before release. If generation continues, the next round reconstructs
from true target rows and the committed prefix including the replacement.

Full acceptance consumes the final accepted token in the target, builds the next
p with the entire accepted history, and samples one target bonus. The next
nonempty round also reconstructs from true target rows. Rebuilding every proposal
round intentionally avoids asserting that draft KV rewind repairs teacher
alignment or that target GDN state can be repaired by shortening a cursor. No
rebuild is needed after the final output because no later proposal is evaluated.

## Actual mapped q and stochastic verification

The complete map has exactly 131072 unique in-range IDs in a 248320-ID target
domain. Every actual host BF16 logit must be finite. History counts are in TARGET
ID space, including history IDs outside proposal support. For each shortlist row:

```text
score = actual_BF16_logit - presence * (target_count > 0)
        - frequency * target_count
```

`mapped_distribution` implements the shortlist transform independently of the
ordinary full-vocabulary builder: descending penalized scores, ascending target
ID for numerical ties, signed-zero canonicalization, resolved top-k (zero means
twenty), temperature softmax, nucleus top-p including its crossing token, min-p
inclusive threshold, then `Distribution::from_weights` normalization. Temperature
zero selects the lowest target-ID penalized maximum. Nonmaximum exponentials may
underflow, but the maximum retains unit weight. Parameter validation uses the
existing request contract.

Weights occupy a full target-domain f64 vector with exact zero outside support.
There are no fabricated negative-infinity BF16 values, no guessed q, and no
rounding of penalty-adjusted scores back to BF16. The retained q used to sample
the proposal is the same object passed to verification. Target p comes from the
actual M=1 forward after pending, using exactly the same history as q before
either acceptance or replacement appends a token.

`distribution::verify` accepts with `min(1,p[x]/q[x])`; rejection samples from
normalized `max(0,p-q)`, including IDs outside the proposal map. A zero residual
on reachable rejection is an error, not a fallback to p. Full acceptance uses
`full_accept_bonus` with fresh target p after the entire accepted prefix.

## RNG, reporting, and retirement

One `SequenceRng` starts from `request.seed` for each call. The fixed schedule is
one initial target draw; then, interleaved per visited proposal, one proposal draw
and two fresh verification draws, including accepted proposals; then one fresh
target bonus only on full acceptance. Empty chains draw one target bonus. There
are no unused speculative draws. Another sequence cannot consume this sequence's
RNG. Equal seeds replay only with the same driver, distributions, and schedule;
ordinary and MTP same-seed paths are not claimed equal.

JSON reports generated IDs, actual request parameters, capacities, injective map
status, true hidden/history lengths, target cursor, per-round draft cursor before
retirement, proposed-token p/q and q support, accepted counts, residual
replacement, and bonus. There is no live final draft cursor: every draft has
already been retired, so `draft_final_past` is null rather than a fabricated
aligned cursor.

Counters cover successful target/native forwards and rows, native head calls,
reconstruction events and rows, target normalizations, hidden exports and copied
bytes, target/draft logit downloads and bytes, and each RNG draw category. Rebuild
forwards are included in total draft forwards. Copy counters describe explicit
API-level hidden exports, not internal norm/projection allocations, kernel
traffic, or total device memory transfers. Errors return `Err`, not partial
success JSON. No timings are emitted.

`Retired<T>` drains the whole CUDA context in its `Drop` body before T's fields
drop, on normal return, error propagation, or unwind. Target state, retained
teacher rows, draft state/output, copied raw hidden, normalization outputs, and
hidden-only temporary outputs are protected. Transfer out of a temporary wrapper
occurs only after an explicit context drain. Recursive output replacement also
drains before releasing the previous hidden. Existing synchronous/native operator
interfaces retain responsibility for their internal temporaries and same-legacy-
stream pool reuse; this module adds no unsafe operations or asynchronous launch
wrappers. `drain_chain_context` exits without unwinding when completion cannot
be established, so failed completion does not authorize freeing driver owners.

## Authored tests and verification limits

Nine deterministic pure-helper tests use hand-computed fixtures, not captured
GPU evidence. They cover a nonidentity map with analytic logistic masses and
zero outside support; repeated target-ID penalties with unmapped history;
target-ID signed-zero tie ordering; top-k-relative nucleus crossing and inclusive
min-p; duplicate/out-of-range maps, nonfinite logits, bad parameters and history;
finite BF16 extrema, subnormals and tiny temperature; independent sequence replay;
top-k zero resolving to twenty; and mapped q acceptance/residual/bonus behavior
with residual mass entirely outside proposal support. The residual fixture pins
the strict acceptance boundary p/q=1/2 using supplied uniforms, not random luck.

The patch tool applied Rust formatting. Source inspection checked callable
interfaces, prefix transitions, fixed output budgeting, owner retirement,
post-filter probability construction, and the source/function size budgets.
Cargo, compiler diagnostics, Clippy, test execution, actual GPU calls, sanitizer
coverage, memory accounting, and live probability/replay comparisons are UNRUN
under this worker's constraints. Parent must register/integrate and perform those
checks. This is a complete driver source deliverable, not a runtime qualification.
