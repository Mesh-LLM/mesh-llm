#!/usr/bin/env bash
set -Euo pipefail
R=$(dirname "$(realpath "$0")")
OLD=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql
exec > "$R/finish.console.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$R/finish.exit"' EXIT
export PATH="$R/tooling:/usr/local/cuda/bin:/opt/cuda/bin:/usr/local/bin:/usr/bin"
export CARGO_BUILD_JOBS=4
for name in ${!MESH_SPECIALIZE_@}; do unset "$name"; done
unset CARGO_TARGET_DIR RUSTFLAGS RUSTC RUSTC_WRAPPER
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9 || exit 73
cd "$R/src" || exit 1
just with-lld cargo test -p mesh-specialize --all-features --lib driver::function_cache -- --test-threads=1 > "$R/tests-function-cache.log" 2>&1
rc=$?; printf '%s\n' "$rc" > "$R/tests-function-cache.exit"
[[ $rc == 0 ]] || exit "$rc"
rg '^test result: ok\. 2 passed; 0 failed;' "$R/tests-function-cache.log" || exit 1
diff -qr "$R/baseline-archive" "$OLD/src" --exclude=target --exclude=.deps > "$R/old-archive-source-equivalence-final.log" || exit 1
for kind in baseline candidate; do
    source="$OLD/broader-validation-check.log"
    [[ $kind == baseline ]] || source="$R/broader-validation-check.log"
    rg '^error\[|^error: could not compile' "$source" | LC_ALL=C sort > "$R/$kind-broad-errors.txt"
done
diff -u "$R/baseline-broad-errors.txt" "$R/candidate-broad-errors.txt" > "$R/broad-error-equivalence.log" || exit 1
cmp "$R/clippy-diagnostics.txt" "$OLD/clippy-diagnostics.txt" || exit 1
sha256sum --check "$R/old-evidence.sha256" > "$R/final-old-binding.log" || exit 1
sha256sum --check "$R/installed-before-launch.sha256" > "$R/final-installed.log" || exit 1
sha256sum --check "$R/candidate-files.sha256" > "$R/final-source-binding.log" || exit 1
cmp "$R/bundle/xtask" target/release/xtask || exit 1
cmp "$R/bundle/probes.ptx" target/specialize/probes.ptx || exit 1
cmp "$R/bundle/probes.ptx" "$OLD/bundle/probes.ptx" || exit 1
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p MainPID > "$R/services-final.txt"
cmp "$R/services-before.txt" "$R/services-final.txt" || exit 1
curl --max-time 15 -fsS -o "$R/health-final.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$R/health-final.code"
[[ $(<"$R/health-final.code") == 200 ]] || exit 1
sha256sum "$R/bundle/xtask" "$OLD/bundle/xtask" "$R/bundle/probes.ptx" "$R/head.tar" "$R/overlay-clean.tar" "$R/worktree.diff" "$R/head-inputs.sha256" "$R/baseline-inputs.sha256" "$R/candidate-inputs.sha256" "$R/candidate-files.sha256" "$R/changed-source-bindings.sha256" "$R/build.sh" "$R/setup.sh" "$R/finish.sh" > "$R/final-hashes.txt"
jq --rawfile hashes "$R/final-hashes.txt" --rawfile cache "$R/tests-function-cache.log" '. + {final_verdict:"BUILD_AND_TARGETED_TESTS_VERIFIED_WITH_KNOWN_BASELINE_FAILURES",initial_task_exit_preserved:1,final_hashes:$hashes,cache_tests:{filter:"driver::function_cache",passed:2,exit:0},receipt_corrections:["Initial cache filter selected zero; corrected real library filter passed two tests", "Full prior archive-to-built-tree diff selected generated .deps/linker-probes; excluding generated .deps and target proves source identity", "Broad diagnostic diff included nondeterministic warning location; sorted actual compile error identities are identical"],known_failures:{clippy_exit:101,clippy:"same 13-error baseline per lib and lib-test",broad_validator_exit:101,broad_validator:"same two unresolved crate::kernels imports"},counts:{launch_args:6,completion:29,completion_ignored:1,function_cache:2,device_progress:19,suffix:5,fp8_verify_path:9,xtask:137}}' "$R/result.json" > "$R/result-final.json"
cp "$R/result.json" "$R/result-initial.json"
cp "$R/result-final.json" "$R/result.json"
sha256sum "$R/result-final.json" "$R/final-hashes.txt" "$R/result.json" "$R/result-initial.json" "$R/exitcodes.json" "$R/unit-start.txt" "$R/services-final.txt" "$R/health-final.code" > "$R/receipt.sha256"
