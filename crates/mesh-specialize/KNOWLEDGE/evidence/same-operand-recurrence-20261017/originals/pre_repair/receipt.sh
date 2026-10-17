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
xargs -0 sha256sum < "$root/paths.nul" > "$root/source-after.sha256"
diff -u "$root/source.sha256" "$root/source-after.sha256" > "$root/source-preserved.diff"
while IFS= read -r path; do sha256sum "$path"; done < "$root/owned-paths.txt" > "$root/diagnostic-sources.sha256"
systemctl --user show same-operand-build-sVj7Be.service -p ActiveState -p SubState -p Result -p ExecMainCode -p ExecMainStatus -p MemoryMax -p PrivateDevices -p MemoryPeak > "$root/unit-final.txt"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > "$root/services-final.txt"
curl --max-time 10 -sS -o "$root/health-final.body" -w '%{http_code}\n' http://127.0.0.1:1235/health > "$root/health-final.code"
diff -u "$root/services-before.txt" "$root/services-final.txt" > "$root/services-preserved.log"
test "$(< "$root/health-final.code")" = 200
for name in same-fixture operands comparison cuda-checker public-checker xtask-stream-verify; do
    printf '\n%s\n' "$name"
    rg '^test .* \.\.\. |^test result:' "$root/$name.log"
done > "$root/test-summaries.txt"
for receipt in "$root"/*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(< "$receipt")"; done > "$root/exitcodes.tsv"
cd "$root"
sha256sum head.tar overlay.tar worktree.diff index.diff source.sha256 source-after.sha256 diagnostic-sources.sha256 bundle/xtask bundle/probes.ptx bundle.tar.gz build.sh setup.sh snapshot.sh receipt.sh > receipt.sha256
sha256sum ./*.log ./*.exit ./*.command ./*.diagnostics ./*.txt receipt.sha256 installed-before-launch.sha256 > evidence.sha256
cat exitcodes.tsv bundle.sha256 receipt.sha256 unit-final.txt services-final.txt health-final.code test-summaries.txt
