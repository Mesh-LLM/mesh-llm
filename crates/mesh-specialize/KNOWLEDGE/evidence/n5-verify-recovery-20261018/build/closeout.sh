#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/closeout.log" 2>&1
exec 9>/tmp/mesh-specialize-build.lock
flock -n 9
test "$(< "$root/completed.exit")" = 0
systemctl --user show n5-verify-recovery-1OOgEk.service -p LoadState -p ActiveState -p Result -p ExecMainCode -p ExecMainStatus -p ExecMainStartTimestamp -p ExecMainExitTimestamp > "$root/unit-final.txt"
for kind in all-target-check warning-denying-check strict-clippy library-clippy; do
    for side in baseline candidate; do
        perl -00 -e '@blocks=<>; print sort @blocks' "$root/$side-$kind.diagnostics" > "$root/$side-$kind.sorted-diagnostics"
    done
    code=0
    diff -u "$root/baseline-$kind.sorted-diagnostics" "$root/candidate-$kind.sorted-diagnostics" > "$root/$kind-sorted-equivalence.diff" || code=$?
    printf '%s\n' "$code" > "$root/$kind-sorted-equivalence.exit"
    test "$code" = 0
done
for side in baseline candidate; do
    prefix=''
    if [[ $side == baseline ]]; then prefix=baseline-; fi
    for kind in all-target-check warning-denying-check strict-clippy library-clippy; do
        rg '^error(?:\[[^]]+\])?:' "$root/$prefix$kind.stderr" > "$root/$side-$kind.error-headings"
    done
done
rg '^test .* \.\.\. ok$' "$root/trial-finalization.stdout" | sort > "$root/finalization-tests.txt"
rg '^test .* \.\.\. ok$' "$root/recovery.stdout" | sort > "$root/recovery-tests.txt"
comm -12 "$root/finalization-tests.txt" "$root/recovery-tests.txt" > "$root/finalization-overlap.txt"
test "$(wc -l < "$root/finalization-overlap.txt")" = 6
cd "$root/src"
sha256sum --quiet -c "$root/source-before.sha256"
xargs -0 sha256sum < "$root/owned-paths.nul" > "$root/owned-after.sha256"
cmp "$root/owned-before.sha256" "$root/owned-after.sha256"
cd "$root/baseline"
sha256sum --quiet -c "$root/baseline-before.sha256"
cd "$root"
sha256sum --quiet -c remote-inputs.sha256
sha256sum --quiet -c bundle.sha256
code=0
"$root/bundle/xtask" specialize qwen-stream-verify-check --help > "$root/qa-help.stdout" 2> "$root/qa-help.stderr" || code=$?
printf '%s\n' "$code" > "$root/qa-help.exit"
test "$code" = 1
code=0
"$root/bundle/xtask" specialize qwen-stream-verify-check --artifact /nonexistent --tokens 1 --depth 2 --ptx /nonexistent --device 0 --output "$root/forbidden-output.json" > "$root/qa-invalid-depth.stdout" 2> "$root/qa-invalid-depth.stderr" || code=$?
printf '%s\n' "$code" > "$root/qa-invalid-depth.exit"
test "$code" = 1
rg 'verify depth must be 1 or 4' "$root/qa-invalid-depth.stderr"
test ! -e "$root/forbidden-output.json"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-closeout.txt"
cmp "$root/services-before.txt" "$root/services-closeout.txt"
test "$(systemctl --user is-active ninfer-qwen38.service)" = active
test "$(systemctl --user is-active battlecity-comfy.service || true)" = inactive
curl --max-time 10 -sS -o "$root/health-closeout.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-closeout.code"
test "$(< "$root/health-closeout.code")" = 200
ps -eo pid,ppid,comm,args > "$root/final-processes.txt"
printf 'CLOSEOUT_SUCCESS\n'
