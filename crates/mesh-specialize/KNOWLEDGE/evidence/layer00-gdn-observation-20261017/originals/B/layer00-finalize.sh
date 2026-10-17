#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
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
code=0
diff -qr --exclude=target "$root/baseline" "$root/src" > "$root/baseline-source-delta.log" || code=$?
printf '%s\n' "$code" > "$root/baseline-source-delta.exit"
cd "$root/src"
sha256sum --quiet -c "$root/source.sha256" > "$root/final-source-check.log"
sha256sum crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check.rs crates/mesh-specialize/src/kernels/stream_verify_check.rs crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_diagnostic.rs crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_comparison.rs crates/mesh-specialize/src/kernels/cuda/stream_forward/verify_check/layer00_comparison_tests.rs > "$root/diagnostic-sources.sha256"
systemctl --user show layer00-gdn-build-Op6pl1.service -p ActiveState -p SubState -p Result -p ExecMainCode -p ExecMainStatus -p MemoryMax -p PrivateDevices > "$root/unit-final.txt"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-final.txt"
curl --max-time 10 -sS -o "$root/health-final.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-final.code"
diff -u "$root/services-before.txt" "$root/services-final.txt" > "$root/services-preserved.log"
cd "$root"
sha256sum source.tar baseline-overrides.tar worktree.diff index.diff source.sha256 source-after.sha256 local-source-final.sha256 diagnostic-sources.sha256 bundle/xtask bundle/probes.ptx bundle.tar.gz layer00-build.sh layer00-setup.sh layer00-finalize.sh > receipt.sha256
cat diagnostic-sources.sha256 baseline-source-delta.log all-target-check-equivalence.exit strict-clippy-equivalence.exit unit-final.txt
