# FP8 verify V vector staging: promotion evidence, 2026-10-30

Unset `MESH_SPECIALIZE_KV_FP8_VERIFY_VECTOR` now follows the v2 parent: wherever FP8 verify v2
runs, its V staging uses eight-channel `ld.shared.v2.b32` / `st.shared.v4.b32` (NInfer's 8-channel
V expansion). Explicit `on` still requires v2; `off` keeps the v2 staging as the control. The
E4M3x2 to FP16x2 conversion and FP16x2 multiply are unchanged: EXACT.

Operator (`kv-fp8-verify-v2-check`): all passed, existing dequantized-cache FP64 tolerances, bitwise
equal to v2 where recorded. FP8 MTP4 pg19-8k 256 outputs, 7 pairs
(`/data/parity4-evidence-20261025/fp8vattn-20261030`): verify ms/round 14.203 -> 14.192, ratio
0.9993 (every pair faster, 0.9988 - 0.9998), wall 0.9993, IDs identical 7/7. Small, as the
attribution predicted (FP8 verify attention gap was 0.035 ms/round).
Safety (`/data/parity4-evidence-20261025/san2-20261030`): synccheck 0 errors, racecheck 0 hazards,
memcheck 0 errors. Host gates: fmt, mesh-specialize lib tests, clippy.
