#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
exec > "$root/finalize.log" 2>&1
trap 'printf "%s\n" "$?" > "$root/finalize.exit"' EXIT
cd "$root"
sha256sum --quiet -c installed-before-launch.sha256
diff -u source-before.sha256 local-final.sha256
for kind in all-target-check strict-clippy; do
    for side in candidate baseline; do
        prefix=''
        if [[ $side == baseline ]]; then prefix=baseline-; fi
        perl -0777 -ne 'while (/^(error(?:\[[^\]]+\])?: (?!could not compile)[^\n]*\n.*?)(?=^(?:error|warning|For more information|Some errors|\s*Checking|\s*Finished)|\z)/msg) { print "$1" }' "$prefix$kind.log" > "$side-$kind.full-diagnostics"
        test -s "$side-$kind.full-diagnostics"
    done
    code=0
    diff -u "baseline-$kind.full-diagnostics" "candidate-$kind.full-diagnostics" > "$kind-full-equivalence.diff" || code=$?
    printf '%s\n' "$code" > "$kind-full-equivalence.exit"
done
mkdir -p head-reference
tar --warning=no-unknown-keyword -xf head.tar -C head-reference
diff -qr --exclude=.deps baseline head-reference > baseline-content-preserved.log
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > services-after.txt
diff -u services-before.txt services-after.txt > services-after.diff
curl --max-time 10 -sS -o health-after.body -w '%{http_code}\n' http://127.0.0.1:1235/health > health-after.code
test "$(cat health-after.code)" = 200
systemctl --user show suffix-9Y5sJp.service -p ActiveState -p SubState -p Result -p ExecMainStatus > observer-final.txt
journalctl --user -u suffix-9Y5sJp.service --no-pager > observer-journal.txt
sha256sum head.txt head.tar source.tar full-input-delta.diff source-before.sha256 source-after.sha256 local-final.sha256 owned.sha256 paths.nul build.sh setup.sh finalize.sh tooling/rustup bundle/xtask bundle/probes.ptx bundle.tar.gz > receipt.sha256
for executable in bash just cargo rustc rustfmt cargo-clippy sccache perl tar; do
    path=$(PATH=/home/ndizazzo/.cargo/bin:/usr/local/bin:/usr/bin command -v "$executable")
    realpath "$path"
    sha256sum "$(realpath "$path")"
done > executable-inputs.sha256
sha256sum /home/ndizazzo/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu/bin/{rustc,cargo} >> executable-inputs.sha256
for receipt in ./*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(cat "$receipt")"; done > final-exitcodes.tsv
