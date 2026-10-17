#!/usr/bin/env bash
set -euo pipefail
R=$(dirname "$(realpath "$0")")
cd "$R/src"
systemctl --user show fp8-repaired-build-PoGKql.service -p ActiveState -p Result -p ExecMainStatus -p MainPID -p MemoryMax -p PrivateDevices > "$R/unit-terminal.txt"
journalctl --user -u fp8-repaired-build-PoGKql.service --no-pager > "$R/unit-journal.log"
sha256sum --check "$R/hashes.txt" > "$R/final-hash-check.log"
sha256sum --check "$R/old-evidence.sha256" > "$R/final-old-check.log"
sha256sum crates/mesh-specialize/src/kernels/cuda/fp8_verify_path_check.rs crates/mesh-specialize/src/kernels/cuda/fp8_verify_path_check/*.rs crates/mesh-specialize/src/kernels/fp8_verify_path*.rs > "$R/diagnostic-sources.sha256"
rg '^test .*fp8_verify_path|^test result:' "$R/fixture-tests.log" "$R/xtask-tests.log" > "$R/test-summary.txt"
sha256sum "$R/result.json" "$R/exitcodes.json" "$R/hashes.txt" "$R/unit-terminal.txt" "$R/diagnostic-sources.sha256" "$R/finalize.sh" > "$R/receipt.sha256"
cat "$R/test-summary.txt" "$R/diagnostic-sources.sha256" "$R/receipt.sha256" "$R/unit-terminal.txt" "$R/health-after.code"
