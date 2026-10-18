#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
cd "$root"
mkdir src baseline tooling
tar -xzf candidate.tar.gz -C src
tar -xzf baseline.tar.gz -C baseline
cp /home/ndizazzo/dev/mesh/worktrees/same-verify-recovery-20261018.qRl47J/tooling/rustup tooling/rustup
chmod 555 tooling/rustup
sha256sum candidate.tar.gz baseline.tar.gz tracked.diff source-before.sha256 owned-before.sha256 > remote-inputs.sha256
cd "$root/src"
sha256sum --quiet -c "$root/source-before.sha256"
sha256sum --quiet -c "$root/owned-before.sha256"
cd "$root"
diff -qr baseline src > snapshot-differences.txt || test "$?" = 1
test "$(wc -l < snapshot-differences.txt)" = 28
while IFS= read -r path; do
    if [[ -f "baseline/$path" ]]; then
        if cmp -s "baseline/$path" "src/$path"; then exit 2; fi
    else
        test -f "src/$path"
    fi
done < owned-paths.txt
cd "$root/baseline"
tar -tzf "$root/baseline.tar.gz" | while IFS= read -r path; do
    if [[ -f "$path" && ! -L "$path" ]]; then sha256sum "$path"; fi
done > "$root/baseline-before.sha256"
cd "$root"
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > services-prelaunch.txt
curl --max-time 10 -sS -o health-prelaunch.body -w '%{http_code}\n' http://127.0.0.1:1235/health > health-prelaunch.code
ps -eo pid,ppid,comm,args > prelaunch-processes.txt
sha256sum build.sh setup.sh tooling/rustup > tooling.sha256
