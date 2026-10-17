#!/usr/bin/env bash
set -Eeuo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/finalize.log" 2>&1
trap 'printf "%s\n" "$?" > "$root/finalize.exit"' EXIT
export PATH="$root/tooling:/home/ndizazzo/.cargo/bin:/usr/local/bin:/usr/bin"
export CARGO_BUILD_JOBS=4 CUDA_VISIBLE_DEVICES=''
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
exec 9>/tmp/mesh-specialize-build.lock
flock 9
run() {
    local name=$1 code=0
    shift
    printf '%q ' "$@" > "$root/$name.command"
    date --iso-8601=seconds > "$root/$name.start"
    "$@" > "$root/$name.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$root/$name.exit"
    date --iso-8601=seconds > "$root/$name.end"
}
cd "$root/src"
run boundary-exact-retry just with-lld cargo test --locked -p mesh-specialize --lib kernels::cuda::stream_forward::verify_check::layer00_diagnostic::same_fixture::boundary::tests -- --test-threads=1
run boundary-exact-count rg '^test result: ok\. 7 passed; 0 failed;' "$root/boundary-exact-retry.log"
run fixture-exact-retry just with-lld cargo test --locked -p mesh-specialize --lib kernels::cuda::stream_forward::verify_check::layer00_diagnostic::same_fixture::tests -- --test-threads=1
run fixture-exact-count rg '^test result: ok\. 8 passed; 0 failed;' "$root/fixture-exact-retry.log"
for gate in all-target-check strict-clippy; do
    for side in candidate baseline; do
        file="$root/$gate.log"
        test "$side" != baseline || file="$root/baseline-$gate.log"
        awk '/^error|^warning/ { capture=1 } capture && !/^warning: `mesh-specialize`/ && !/^warning: build failed/ { print }' "$file" > "$root/$side-$gate.diagnostics"
    done
    run "$gate-diagnostic-equivalence" diff -u "$root/candidate-$gate.diagnostics" "$root/baseline-$gate.diagnostics"
done
run final-source-check sha256sum --quiet -c "$root/source-before.sha256"
xargs -0 sha256sum < "$root/paths.nul" > "$root/source-final.sha256"
run final-manifest-equivalence diff -u "$root/source-before.sha256" "$root/source-final.sha256"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-end.txt"
run services-preserved diff -u "$root/services-before.txt" "$root/services-end.txt"
run health-end curl --max-time 10 -sS -o "$root/health-end.body" -w '%{http_code}\n' http://127.0.0.1:1235/health
for log in boundary-exact-retry fixture-exact-retry same-boundary same-fixture operands comparison cuda-checker public-checker xtask-stream-verify; do printf '%s\n' "$log"; rg '^running [0-9]+ tests|^test result:' "$root/$log.log"; done > "$root/test-summaries-final.txt"
for receipt in "$root"/*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(cat "$receipt")"; done > "$root/exitcodes-final.tsv"
sha256sum "$root"/*.sh "$root"/*.tar.gz "$root"/*.diff "$root"/*sha256 "$root"/*.log "$root"/*.exit "$root"/*.command "$root/tooling/rustup" > "$root/evidence.sha256"
test "$(cat "$root/boundary-exact-count.exit")" = 0
test "$(cat "$root/fixture-exact-count.exit")" = 0
printf 'FINAL BUILD-ONLY RECEIPTS COMPLETE; ALL-TARGET CHECK AND CLIPPY REMAIN FAILED\n'
