# Matched runner report status (2026-10-13)

The matched-runner saved `stats.py report`'s status in `report_rc`, then called
`prog`. Since the script ended at that call, Bash returned the progress logger's
status instead. A failed final report could therefore look successful. The runner
now explicitly exits with `report_rc` after emitting the existing progress line.
This is after all benchmark work and leaves the EXIT cleanup trap unchanged.

## Validation

- `bash -n crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/run-matched.sh`: passed.
- Offline execution of the exact report block (`sed -n '225,229p' .../run-matched.sh`) with a temporary `python3` stub returning `REPORT_STATUS=0` and `REPORT_STATUS=7`, and a temporary successful `prog` stub: actual shell exits were `0` and `7`; progress recorded `matched report exit=0 out=offline-fixture` and `matched report exit=7 out=offline-fixture`.
- `python3 crates/mesh-specialize/KNOWLEDGE/evidence/matched-runner-20261011/stats.py --selftest`: passed (11 checks).
- `lsp_diagnostics` was attempted for `run-matched.sh`; the Bash LSP server is not installed and was previously declined.

## Limitations

The offline test exercises the extracted final report block with a stubbed report
command. It does not run the Carrack benchmark, actual report generation against
trial evidence, GPU work, or service cleanup. No SSH or Cargo commands were run.
