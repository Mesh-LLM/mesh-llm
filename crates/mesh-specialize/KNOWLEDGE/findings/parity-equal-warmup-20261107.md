# Equal parity warm-up, 2026-11-07

Status: **UNMEASURED**. I implemented this on an Apple M4 Max (macOS arm64) with
no GPU. The lead will run it on Carrack. Nothing here claims a speedup.

## Policy (user decision)

"The parity harness gives both engines the same untimed GPU warm-up before each
timed prefill."

Background: an RTX 5090 idles at about 195 MHz between requests. Our first
~7 layers of a 106-token prefill ran ~45% slow while the clock ramped. NInfer's
own prefill timer starts ~2 ms after its first kernel, so it starts warm. See
[bench-clock-lead-20261107](bench-clock-lead-20261107.md). Giving both engines
the same untimed spin removes that asymmetry from C2 instead of crediting it to
either engine.

## Manifest

`Manifest.clock_lead_us` (u64, microseconds, `0..=20000`). If it is absent or
zero, the field is omitted on serialization and behaviour is unchanged, so
existing manifests stay valid. `validate::manifest` rejects values above 20000.

## Ours

- The command plan passes `MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US=<clock_lead_us>`
  in the ours job `env`. `execute/admission.rs` rejects a plan whose ours job
  lacks it, carries a different value, sets it when the manifest is off, or
  sets it on an NInfer job.
- `resident_model_bench::clock_lead::admit` now admits the lead with
  `raw-ids-v2` timing and with MTP speculation. It still rejects host-sampled
  MTP (`MESH_SPECIALIZE_SAMPLING`), which has no lead hook.
- `clock_lead::measured(repetition)` returns the lead only for measured
  repetitions (`repetition >= 1`). The raw-ids-v2 warmup (repetition 0) never
  leads.
- Hooks: legacy `run_repetition` (existing), `raw_request::run` (before
  `RequestTiming::new`, so before `request_enter_ns`), and
  `speculation::run` (before `sequence_start` and `decode_timed`, which owns
  the raw request clock). Each hook launches one 256-thread CTA per SM of
  `bench_clock_lead_spin` on the forward/target stream and synchronizes that
  stream before the timer starts. Each measured repetition then records
  `clock_lead_us`.
- `raw.rs` requires the warmup to carry no `clock_lead_us` and the measured
  request's `clock_lead_us` to equal the manifest value (null when off).

## NInfer (development-only adapter tooling; remove before shipping)

- `parity-bench-ninfer` passes `--clock-lead-us <clock_lead_us>` to the adapter
  only when the value is non-zero, so an adapter built before this change still
  works for manifests with the lead off.
- `ninfer_parity_adapter.cpp` `--clock-lead-us N` (0 or absent = off,
  `0..=20000`; rejected with `--sequence`). It runs after the warmup
  `run_once`. Before each measured `run_once`, and so before its `begin`
  timestamp, it spins every SM for N µs through the CUDA driver API, loaded
  with `dlopen("libcuda.so.1")`: `cuInit`, `cuDevicePrimaryCtxRetain` on the
  same ordinal so it shares NInfer's primary context, `cuModuleLoadData` of an
  embedded `%globaltimer` busy-wait PTX, then `cuLaunchKernel` with one
  256-thread CTA per SM and `cuCtxSynchronize`. The report records
  `options.clock_lead_us`.
- `build-adapter.sh` appends `-ldl`. libcuda itself is not linked.
- `ninfer.rs` rejects an adapter report whose `options.clock_lead_us` differs
  from the manifest. An absent field reads as 0.

This adapter change is harness-only C++. It never enters mesh-specialize
product code, and it must be removed before shipping.

## Outside timers

On both sides the spin finishes (stream or context synchronize) before the
request-enter timestamp. It is therefore excluded from target prefill, TTFT,
decode, and the full-request wall time that both sides report. The two engines
still differ in work between the spin and their first kernel: our session
allocation versus NInfer's `prepare_tokens` and submit. The spin narrows the
clock-ramp asymmetry. It does not equalize those differences.

## Validation

Host-only checks; see the change report for exit codes. The C++ cannot be built
here because the NInfer headers are absent. Only the new `ClockLead` block was
syntax-checked standalone with `c++ -std=c++20 -fsyntax-only`. GPU behaviour,
primary-context sharing, achieved clocks, and the C2 effect are unverified.
