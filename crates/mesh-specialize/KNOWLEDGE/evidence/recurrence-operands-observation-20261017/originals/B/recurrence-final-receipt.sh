#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
test "$(< "$root/task.exit")" = 0
for kind in all-target-check strict-clippy; do
    for side in candidate baseline; do
        prefix=''
        if [[ $side == baseline ]]; then prefix=baseline-; fi
        rg '^(error|[[:space:]]*-->).*' "$root/$prefix$kind.log" | sort > "$root/$side-$kind.diagnostics"
    done
    code=0
    diff -u "$root/baseline-$kind.diagnostics" "$root/candidate-$kind.diagnostics" > "$root/$kind-equivalence.log" || code=$?
    printf '%s\n' "$code" > "$root/$kind-equivalence.exit"
done
cd "$root/src"
sha256sum --quiet -c "$root/source.sha256" > "$root/final-source-check.log"
sha256sum crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic.rs crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic/*.rs crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_comparison.rs crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check.rs crates/mesh-specialize/src/kernels/stream_verify_check.rs crates/mesh-specialize/KNOWLEDGE/findings/layer00-gdn-diagnostic-20261017.md > "$root/diagnostic-sources.sha256"
systemctl --user show recurrence-operands-final-Rmvpd7.service -p ActiveState -p SubState -p Result -p ExecMainCode -p ExecMainStatus -p MemoryMax -p PrivateDevices > "$root/unit-final.txt"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-final.txt"
curl --max-time 10 -sS -o "$root/health-final.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-final.code"
diff -u "$root/services-before.txt" "$root/services-final.txt" > "$root/services-preserved.log"
test "$(< "$root/health-final.code")" = 200
for name in operands comparison cuda-checker public-checker xtask-stream-verify; do
    printf '\n%s\n' "$name"
    rg '^test .* \.\.\. |^test result:' "$root/$name.log"
done > "$root/test-summaries.txt"
cd "$root"
sha256sum source.tar head.tar worktree.diff index.diff source.sha256 diagnostic-sources.sha256 bundle/xtask bundle/probes.ptx bundle.tar.gz recurrence-final-build.sh recurrence-final-setup.sh recurrence-final-receipt.sh > receipt.sha256
sha256sum ./*.log ./*.exit ./*.command ./*.diagnostics ./*.txt ./*.sha256 > evidence.sha256
cat receipt.sha256 exitcodes.tsv all-target-check-equivalence.exit strict-clippy-equivalence.exit unit-final.txt services-final.txt health-final.code
