#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/same-verify-recovery-20261018.qRl47J
exec > "$root/closeout-v2.log" 2>&1
printf 'Prior tar metadata comparison failed on archive uid/gid/mode differences; retained unchanged. Compare bodies independently below.\n'
mkdir "$root/baseline-pristine"
tar -xzf "$root/baseline.tar.gz" -C "$root/baseline-pristine"
tar -tzf "$root/baseline.tar.gz" > "$root/baseline-paths.txt"
for side in baseline baseline-pristine; do
    cd "$root/$side"
    while IFS= read -r path; do
        if [[ -f $path && ! -L $path ]]; then sha256sum "$path"; fi
    done < "$root/baseline-paths.txt" > "$root/$side-body.sha256"
done
cmp "$root/baseline-body.sha256" "$root/baseline-pristine-body.sha256"
printf '0\n' > "$root/baseline-body-equivalence.exit"
cd "$root/src"
sha256sum --quiet -c "$root/source-before.sha256"
cmp "$root/source-before.sha256" "$root/source-after.sha256"
cmp "$root/owned-before.sha256" "$root/owned-after.sha256"
diff -u "$root/services-before.txt" "$root/services-after.txt" > "$root/services.diff"
test "$(< "$root/health-after.code")" = 200
systemctl --user show same-verify-recovery-qRl47J -p ActiveState -p Result -p ExecMainStatus -p MemoryPeak -p CPUUsageNSec > "$root/unit-final.txt"
ps -eo pid,ppid,comm,args > "$root/final-processes.txt"
for receipt in "$root"/*.exit; do printf '%s\t%s\n' "$(basename "$receipt")" "$(< "$receipt")"; done > "$root/exitcodes.tsv"
comm -12 <(rg '^test .* \.\.\. ok$' "$root/recovery.stdout" | sort) <(rg '^test .* \.\.\. ok$' "$root/repair.stdout" | sort) > "$root/recovery-repair-overlap.txt"
wc -l "$root/recovery-repair-overlap.txt" > "$root/recovery-repair-overlap.count"
sha256sum "$root/source-before.sha256" "$root/source-after.sha256" "$root/owned-before.sha256" "$root/owned-after.sha256" "$root/baseline-body.sha256" > "$root/source-bindings.sha256"
cd "$root"
tar -czf receipts.tar.gz --exclude=receipts.tar.gz --exclude=src --exclude=baseline --exclude=baseline-pristine --exclude=baseline-target --exclude=bundle --exclude=candidate.tar.gz --exclude=baseline.tar.gz --exclude=bundle.tar.gz .
sha256sum receipts.tar.gz > receipts.sha256
chmod -R a-w "$root/src" "$root/baseline" "$root/baseline-pristine" "$root/bundle"
printf 'closeout complete\n'
