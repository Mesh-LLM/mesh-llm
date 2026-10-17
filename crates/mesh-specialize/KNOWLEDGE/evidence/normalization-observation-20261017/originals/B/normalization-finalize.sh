#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
cd "$root"
test "$(cat task.exit)" = 0
diff -u source-before.sha256 local-final.sha256 > local-source-equivalence.diff
sha256sum --quiet -c installed-before-launch.sha256 > installed-preserved.log
diff -qr --exclude=.deps head-reference baseline > baseline-head-content-final.log
systemctl --user show ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID > services-post.txt
diff -u services-before.txt services-post.txt > services-post-preserved.diff
curl --max-time 10 -sS -o health-post.body -w '%{http_code}\n' http://127.0.0.1:1235/health > health-post.code
test "$(cat health-post.code)" = 200
test "$(cat normalization-count.exit)" = 0
test "$(wc -l < unique-tests.txt)" = 40
tmux capture-pane -p -S -200 -t normalization-UmGwP9 > observer-final.txt
tmux kill-session -t normalization-UmGwP9
sha256sum source.tar head.tar full-input-delta.diff head.txt owned.sha256 source-before.sha256 source-after.sha256 local-final.sha256 normalization-build.sh normalization-setup.sh normalization-finalize.sh tooling/rustup bundle/xtask bundle/probes.ptx bundle.tar.gz > receipt.sha256
sha256sum ./*.log ./*.exit ./*.command ./*.diagnostics ./*.txt ./*.diff ./*.sha256 > evidence.sha256
printf 'FINAL_RECEIPTS_COMPLETE\n'
