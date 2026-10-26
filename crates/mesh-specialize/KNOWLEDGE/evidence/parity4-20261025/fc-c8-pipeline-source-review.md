# C8 pipeline source ownership review

A bounded independent read-only review found no confirmed correctness defect in
the candidate copy/wait schedule, staging-slot ownership, CTA barrier
participation, final-window predication or reduction scratch reuse. The parent
inspected the cited pipeline, staging, reduction and checker code after the
review. This is a source audit, not a device safety or equivalence result.

## Checked invariants

- `pipeline.rs:50-72` drains prologue copies before consumption. Each next
  iteration stages into the other slot, waits for its copies and reaches a
  CTA barrier before advancing. The preceding barrier ends all readers before
  a staging slot is overwritten two iterations later.
- `staging.rs:46-95` commits one group per thread after its weight, scale and
  live-token copies. At most one group per thread is outstanding. Iteration
  19 issues no copy; iteration 18 drains the final group.
- `pipeline.rs:26-30` returns excess windows uniformly before barriers.
  Live-token copy bounds and output predicates retain the control contract.
  Inactive columns do not contribute to live token columns.
- The pipeline invokes the existing `consume::<true>` in unchanged iteration
  order. `native_mtp_q8_sliced_k_fc.rs:90-123` starts reduction with a CTA
  barrier, ending final consumption before slot zero becomes scratch.

## Checker coverage and limits

The 44 synthetic cases span eleven shapes and four fixture patterns. Exact
current-C8 comparison covers every live BF16 output across normal/excess
windows, two output poisons and repeated launches. Guard and immutable-input
checks remain rejecting gates. Cancellation and rounding fixtures also have
all-output analytic checks.

Independent selected-row scalar checks run only at T1/T5. Signed dyadic,
cancellation and rounding fixtures require exact scalar BF16 equality. Random
non-dyadic scalar differences are diagnostic, not a rejecting arithmetic gate.
The parent inspected the independent CPU reference implementation and fixture
construction: it decodes signed codes and FP16 scales on the CPU and computes
both a scalar FP32 sliced schedule and a separate FP64 sum. It does not call
the device candidate. Scalar summation does not establish MMA internal
accumulation identity. No random GPU-versus-FP64 tolerance is introduced.

The retained-real-weight checker is differential, not an independent arithmetic
oracle. Captured actual stem inputs remain missing. The queued synthetic,
retained-real-weight, strict sanitizer and model runs remain separate gates;
none is marked passed by this review. Offline compiler resources establish
neither achieved overlap nor occupancy, safety or performance. Runtime dispatch
and defaults remain unchanged.

## Source binding

Paths below are relative to `crates/mesh-specialize/`.

- `kernels/nvptx/native_mtp_q8_sliced_k_fc/pipeline.rs`: `958705374620957fd010e212de73d8ba9a4192b29bd3e5fa9f3531d671287db5`
- `kernels/nvptx/native_mtp_q8_sliced_k_fc/staging.rs`: `c4c863c674687928f798d7ddea5a051198ef9a577f69bc97367cd0ddead890b4`
- `kernels/nvptx/native_mtp_q8_sliced_k_fc.rs`: `8d8e98f1c1fcda09d023ce79dabed2d0dbed3b1e474e00998ab42e98fc3731cb`
- `src/kernels/cuda/native_mtp_q8_fc_operator/pipeline_check.rs`: `5ae0dc95f7124291a40526bad250248d4de854f610e5d726d0af515e64c99ba0`
- `src/kernels/cuda/native_mtp_q8_fc_operator/fixture.rs`: `5d893340a90ba99659b23acf289e6cdfcdb60e0cf4afffea3c7a36eac11003f1`
- `reference/native_mtp_q8_sliced_k_fc.rs`: `7471a082cfa15fc83acec72d7f29a6791b388033bbab95d496256a3cb9279dee`
