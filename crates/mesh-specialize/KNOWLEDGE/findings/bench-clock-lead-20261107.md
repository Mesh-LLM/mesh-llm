# Benchmark clock lead, 2026-11-07

Status: **UNMEASURED**. This is a measurement experiment. No GPU is available
on the implementation workstation, an Apple M4 Max running macOS arm64.
The lead will measure it on Carrack. No product prefill improvement is claimed.

The supplied nsys observation is that the first roughly seven layers of each
106-token prefill run about 45% slower, then recover around 2.6 ms into the
run. Between repetitions, the GPU reportedly idles at 195 MHz/P8 and reaches
roughly 2925 MHz under load. NInfer reportedly starts timed prefill about
2.16 ms after its first kernel. These observations motivate the hypothesis;
this change does not independently verify them.

`MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US` is read once per process. Unset or `off`
disables it; ASCII decimal integers in 1..=20000 select microseconds. Other
values fail. Use a fresh process for each variant, for example unset versus
`MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US=2160` with otherwise identical commands.

The Rust NVPTX entry `bench_clock_lead_spin(duration_ns: u64)` repeatedly reads
`%globaltimer` until wrapping elapsed nanoseconds reach the requested duration.
The host queries the device SM count and launches that many 256-thread CTAs
on the model's prefill stream, or the default stream for legacy execution.
Every thread spins; there are no model reads or writes. The launch and stream
synchronization finish before `timed_forward` and before the sequence clock.
The lead is entirely outside reported prefill and decode intervals. The
whole native request wall time still includes this deliberate extra work.
It must never be counted as product prefill or a serving speedup.

Superseded admission (2026-11-07): the lead is now also admitted with raw-ID
timing and MTP speculation on measured repetitions only; see
[parity-equal-warmup-20261107](parity-equal-warmup-20261107.md).

Each ordinary legacy-timing repetition records `clock_lead_us` as an integer
or null. Existing JSON fields and timing definitions stay unchanged when
disabled; the new metadata field is additive. Enabled experiments reject
raw-ID timing and speculation rather than silently omitting the lead on those
separate paths. Warmup and phase-profiler sequences are unchanged.

Validation uses serial Cargo via the assigned `flock-cargo.py` wrapper:

- NVPTX: `cargo +nightly-2026-09-25 build --target nvptx64-nvidia-cuda -Zbuild-std=core --release`
  from `kernels/nvptx`.
- `cargo fmt --all --check`
- `cargo clippy -p mesh-specialize --all-targets --target x86_64-unknown-linux-gnu -- -D warnings`
- `cargo test -p mesh-specialize --lib`

Host tests cover unset, off, bounds, zero, 20001, and malformed values without
mutating the process environment. GPU execution, SM distribution, achieved
clocks, token identity, and matched timing remain unverified. A full-grid spin
requests device activity; actual SM placement and clock ramp require the
Carrack trace. Compare paired baseline/lead runs with identical prompts,
outputs, execution mode, and idle protocol, and retain the lead duration in
every report.

## GPU result (2026-11-07, `flag-batch-galaxy-20261107-v9`)

Archive `galaxy-source-20261107-v9.tar` (HEAD d1b984a61 plus this experiment only); gates all pass. Speculation off,
legacy timing, default flags; 7 alternating pairs per cell, rotated order. `BATCH_DONE fail=0`, 21/21 pairs, every arm
token-identical to base.

| Cell | base | lead 2000 us | lead 5000 us |
| --- | --- | --- | --- |
| bf16/106 | 18.70 ms | 0.9707 (7/7 faster) | 0.9653 (7/7) |
| fp8/106 | 18.54 ms | 0.9964 (7/7) | 0.9968 (6/7) |
| bf16/512 | 39.57 ms | 0.9958 (7/7) | 0.9950 (7/7) |

Decode is unchanged (0.9998-1.0001). A full-GPU spin outside the timer removes about 0.55-0.65 ms from the bf16
106-token prefill, which is the slow-first-layers loss seen in `prefill106-nsys-lbcombo-galaxy-20261107-v2`. So the
cold-start loss is a GPU clock ramp, not kernel code. The fp8 base is already warmer, presumably because more work runs
before its first GEMM, and gains only 0.35%. With the lead, bf16 and fp8 converge to 18.05 and 18.47 ms. The gain at
512 tokens is a fixed ~0.17-0.2 ms. This experiment is never counted as product prefill. The user chose to give both
engines the same untimed warm-up in the C2 harness (`parity-equal-warmup-20261107.md`).
