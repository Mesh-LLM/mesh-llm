#!/usr/bin/env bash
set -euo pipefail
R=$(dirname "$(realpath "$0")")
OLD=/home/ndizazzo/dev/mesh/worktrees/fp8-verify-path-repaired-20261017.PoGKql
mv "$R/src" "$R/initial-export-with-apple-metadata"
mkdir "$R/src"
tar xf "$R/head.tar" -C "$R/src"
tar xf "$R/overlay-clean.tar" -C "$R/src"
for tree in head baseline-archive src; do
    (
        cd "$R/$tree"
        find . -type f ! -path './crates/mesh-specialize/KNOWLEDGE/evidence/fp8-verify-path-check-20261017/*' ! -path './crates/mesh-specialize/KNOWLEDGE/findings/fp8-verify-path-check-20261017.md' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
    ) > "$R/$tree-inputs.sha256"
done
cp "$R/baseline-archive-inputs.sha256" "$R/baseline-inputs.sha256"
cp "$R/src-inputs.sha256" "$R/candidate-inputs.sha256"
cmp "$R/head-inputs.sha256" "$R/baseline-inputs.sha256"
diff -qr "$R/head" "$R/src" > "$R/candidate-clean-differences.log" || [[ $? == 1 ]]
(
    cd "$R/src"
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
) > "$R/candidate-files.sha256"
sha256sum "$OLD"/{build.sh,setup.sh,finalize.sh,result.json,receipt.sha256,hashes.txt,source.tar,host-build.log,host-build.exit,ptx-build.log,ptx-build.exit,task.exit,toolchain.txt,bundle/xtask,bundle/probes.ptx} > "$R/old-evidence.sha256"
sha256sum "$R/build.sh" "$R/setup.sh" "$R/tooling/rustup" "$R/head.tar" "$R/overlay-clean.tar" "$R/worktree.diff" "$R/head-inputs.sha256" "$R/candidate-inputs.sha256" "$R/candidate-files.sha256" > "$R/installed-before-launch.sha256"
bash -n "$R/build.sh"
UNIT=mtp-stack-build-Pi7Phu
printf '%s\n' "$UNIT" > "$R/unit.txt"
systemd-run --user --unit="$UNIT" --property=MemoryMax=40G --property=PrivateDevices=yes --property=RemainAfterExit=yes /bin/bash "$R/build.sh" > "$R/launch.log" 2>&1
systemctl --user show "$UNIT" -p MemoryMax -p PrivateDevices -p ExecStart -p ActiveState > "$R/unit-start.txt"
cat "$R/unit-start.txt" "$R/launch.log"
