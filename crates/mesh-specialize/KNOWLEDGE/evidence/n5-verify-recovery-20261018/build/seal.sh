#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(realpath "$0")")
cd "$root"
journalctl --user -u n5-verify-recovery-1OOgEk.service --no-pager > unit-journal.txt
journalctl --user -u n5-closeout-1OOgEk.service --no-pager > closeout-journal.txt
cmp source-before.sha256 source-final.sha256
cmp owned-before.sha256 owned-final.sha256
cmp index-before.sha256 index-final.sha256
cmp status-before.txt status-final.txt
for receipt in *.exit; do printf '%s\t%s\n' "$receipt" "$(< "$receipt")"; done > exitcodes.tsv
printf '%s\n' 'CPU/build only. No GPU context, inference, model loading, sanitizer, or profiler executed.' '113 selected executions, 107 unique tests; all 6 trial_finalization tests overlap recovery.' 'Strict failures remain failures. Sorted diagnostic blocks match fresh baseline.' 'Initial strict-clippy text equivalence exited 1 because block order differed; receipt retained.' 'macOS provenance xattr extraction warnings retained in setup-extraction-warnings.log; file SHA checks pass.' 'Unit-final.txt describes an unloaded transient unit, not launch settings; unit-launch.txt records MemoryMax=40G and PrivateDevices=yes.' 'No source edits, formatting writes, index mutation, service changes, or evidence deletion.' 'Bash LSP unavailable; temporary scripts passed bash syntax checks.' > limitations.txt
sha256sum --quiet -c remote-inputs.sha256
sha256sum --quiet -c bundle.sha256
for receipt in *; do
    if [[ -f "$receipt" && "$receipt" != receipts.sha256 && "$receipt" != receipts.tar.gz ]]; then sha256sum "$receipt"; fi
done > receipts.sha256
tar -czf receipts.tar.gz --files-from=<(for receipt in *; do if [[ -f "$receipt" && "$receipt" != *.tar.gz ]]; then printf '%s\n' "$receipt"; fi; done)
sha256sum receipts.tar.gz > receipts-archive.sha256
chmod -R a-w "$root"
printf 'SEALED %s\n' "$root"
