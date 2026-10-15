# K17408 FP8 add operator trial, first batch

Status: registration and static integration source complete; CPU test execution, native build, GPU arithmetic, sanitizers, quality, speed, and promotion NOTRUN pending parent evidence. This is a synthetic arithmetic and ownership trial, not model evidence or G0 authentication.

Owned source paths:
- `src/kernels/cuda/candidate_fp8_add_trial.rs`
- `KNOWLEDGE/findings/candidate-fp8-add-operator-first-batch.md`

The orchestrator resolves fixtures before creating the requested CUDA context, requires SM120, loads supplied PTX unchanged, queries resources for each unique control/candidate entry, and requests exact in-place and disjoint checks with poison values `0x7fc1` and `0xffc2`. Frozen child APIs: `fixtures::cases() -> anyhow::Result<Vec<Fixture>>` and `launch::check(&Context, &Module<'_>, &Fixture, entry, in_place, poison) -> anyhow::Result<Value>`. Child launch/completion modules own uploads, device allocations, launches, synchronization, retained host storage, and drain-before-storage cleanup.

Applicability is shape-specific. Static control `fp8_a16_linear_add_decode_k17408` applies only when N is positive and divisible by 16. Odd-channel fixtures must use dynamic control `fp8_a16_linear_add_decode`. The candidate is `fp8_a16_linear_add_decode_k17408_loads_first` for each fixture. K is exactly 17,408. Existing static K6144 remains untouched.

Pending gates: Cargo/build and LSP integration review; GPU execution; native unfiltered memcheck, synccheck, and racecheck; real-model quality; model throughput; paired candidate/control speed; transient peak memory; promotion decision. No resource metadata here establishes measured SASS or runtime JIT identity. PTX hash belongs to the later CLI wrapper.

Registered parent command shape, not executed:

```text
xtask specialize candidate-fp8-add-check --ptx PATH --device 0 --output NEW_FILE
```
