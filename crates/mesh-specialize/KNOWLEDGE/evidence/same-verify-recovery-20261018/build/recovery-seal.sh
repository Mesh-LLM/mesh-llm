#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/same-verify-recovery-20261018.qRl47J
cd "$root"
printf 'closeout v1 failed metadata-only tar comparison; v2 body comparison passed, receipt tar returned 1 because its open log/root changed during packing. Both failures retained.\n' > packaging-limitations.txt
sha256sum receipts.tar.gz > failed-receipts.sha256
tar -czf receipts-final.tar.gz --exclude=receipts-final.tar.gz --exclude=receipts.tar.gz --exclude=candidate.tar.gz --exclude=baseline.tar.gz --exclude=bundle.tar.gz --exclude=src --exclude=baseline --exclude=baseline-pristine --exclude=baseline-target --exclude=bundle -- *
sha256sum receipts-final.tar.gz > receipts-final.sha256
chmod -R a-w src baseline baseline-pristine bundle
printf '0\n' > seal.exit
