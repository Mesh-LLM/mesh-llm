# Q8 draft prefill qualification receipts, 2026-10-14

This archive records item 7, qualifying wide Q8 draft FC R64T128 and K/V
C128-pair on Carrack. `q8-prefill-a/` contains run manifests, identity and
timing receipts, sanitizer reports/logs, aggregates, and helper scripts.
`q8-prefill-a.console.log` and `q8-prefill-qualification-a.sh` retain runner
output and the qualification command.

## Result and decision

- Selectors in the tested build: `MESH_SPECIALIZE_MTP_Q8_FC_PREFILL=window|r64t128`
  and `MESH_SPECIALIZE_MTP_Q8_KV_PREFILL=window|c128-pair`; both then
  defaulted to `window`.
- Built xtask `acab92e5…`, PTX `f1b02ffb…`, from staged tree
  `18d16bf4`.
- Run: 2026-10-14 10:18–13:02 EDT; arms OFF, FC-only, KV-only, and ON.
- Identity: 24/24 identical across FC-only, KV-only, and ON versus OFF
  (MTP1/MTP4 × BF16/FP8 × input 512/2048), 256 tokens per case.
- ON-arm MTP4 BF16 sanitizers: synccheck graph/eager had 0 errors; racecheck
  graph/eager had 0 hazards with `regex=native_mtp`. This filtered scope does
  not establish full-model race freedom. No OOM; racecheck peak was about
  16.5 GB.
- Timing: 7 AB/BA pairs, 84 valid samples; side `ninfer=OFF`, ours `ON`,
  `gate FAIL`, complete `true`. Decode ON/OFF ratios: MTP1 0.9998/0.9990/0.9962
  at 512/2048/8192; MTP4 0.9994/0.9982/0.9943. Decode failed at 2048 and
  8192 for both modes. Full-request failed at 8192 (1.0034/1.0032).
  Prefill/TTFT stayed within 0.04%. No `improvement_supported` result.
- Capacity/provenance verification was NOT VERIFIED by the gate.
- Decision: reject as default. Both selectors remain opt-in with default
  `window`; no gain is claimed.

## Exclusions

`.pgid`, `.bin`, and files under `inputs/` (token dumps) are excluded. Files
over 5 MB are excluded. The archive is 14 MB, below the 40 MB limit.
