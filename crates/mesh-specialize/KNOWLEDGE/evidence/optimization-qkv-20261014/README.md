# QKV three-way FP8 prefill qualification — 2026-10-14

Candidate: `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE` (default off). Decision: **REJECTED as default**; remains opt-in. No gain is claimed. A 512-only win does not justify a length-dependent default without a length-gated design.

## Identity and timing

21/21 off/on pairs were identical, with 256 generated tokens each, at input lengths 512/8192/32767 and capacity 40960. `report_gate.py --required-pairs 7` saw 42 valid and 0 invalid samples. For mtp0-bf16 at input 512, prefill ON/OFF was 0.9807 (improvement supported), `full_request` 0.9998 supported, and decode was parity. At 8192 the timing gate FAILED: prefill 651.143 -> 660.300 ms (1.0138), `full_request` 1.0021; at 32767 it FAILED: prefill 3711.069 -> 3745.592 ms (1.0088), `full_request` 1.0043. Decode parity held everywhere. `full_request_ms` excludes session allocation.

## Sanitizer status and attempts

Racecheck is **UNQUALIFIED**. Graph and eager at capacities 1024 and 256 were all cgroup-OOM-killed (40G RAM/8G swap scope cap), rc 143, with no `RACECHECK SUMMARY`; these are not evidence of races. Earlier memcheck/synccheck graph+eager had 0 errors (2026-10-13). Attempt D was killed by systemd-oomd at capacity 40960; see [attempt-d/oom-diagnosis.md](attempt-d/oom-diagnosis.md). Attempt C stopped without a receipt.

Attempt C's incomplete receipt is retained under `attempt-c/`. Attempt D retains the specified termination/result receipts, script and console log under `attempt-d/`. Attempt E retains its eligible qualification files and companion scripts, console logs and unit records under `attempt-e/`; `*.pgid`, `*.bin`, and `inputs/` were excluded.

Deviations: Carrack rejected `ManagedOOMSwap/MemoryPressure=omit`; `ManagedOOMPreference=omit` was used. The 256 retries ran after the timing phase because the first OOM detector missed the wording.

Script SHA-256:
- `attempt-d/optimization-qkv-qualification-d-20261014.sh`: `4f00d9979b86643c3c8981b316d64c250a74c03b56f25b605e8856f1c4f5d748`
- `attempt-e/optimization-qkv-qualification-e-20261014.sh`: `7efff5dfcc729f8cd092e877e6410c87868f0ae2645543ac00a9de5743ed0996`
- `attempt-e/optimization-qkv-qualification-e-fallback-20261014.sh`: `197e86eea874a20dda19e57d67c5edd3eb66a232ac41e88dec7f839cde4e1804`

No claim of a speedup or sanitizer qualification follows. Keep `MESH_SPECIALIZE_FP8_PREFILL_TRIPLE` opt-in (default off).
