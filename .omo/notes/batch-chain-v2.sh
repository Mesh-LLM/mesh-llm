#!/usr/bin/env bash
# Parent/operator only (Carrack). One bundle for all opt-in candidates: gates on ARCHIVE, then flag-batch-qual.sh on
# the resulting product, using ARMS and CHECKS. Each step prints a CHAIN line. The batch is skipped when gates fail.
# v2: HARNESS (default flag-batch-qual.sh) and CHECK_REPEATS pass through to the harness.
# Usage: ARCHIVE=<tar> ARCHIVE_SHA=<sha256> TAG=<vN> ARMS=<file> CHECKS=<file> bash batch-chain.sh
set -uo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025; R=$RT/tmp/ulw-resume-20261102.sg9xp3; S=$R/prefetch-scripts-v1
: "${ARCHIVE:?}" "${ARCHIVE_SHA:?}" "${TAG:?}" "${ARMS:?}" "${CHECKS:?}"
G=$R/candidate-gates-20261107-$TAG
t=$(date +%s); bash $R/candidate-gates-20261107-v2.sh "$ARCHIVE" "$ARCHIVE_SHA" "$G" > $R/batch-gates-$TAG.log 2>&1
grc=$?; echo "CHAIN gates rc=$grc s=$(( $(date +%s)-t )) $(grep -E '^GATES [a-z-]+ rc=' $R/batch-gates-$TAG.log | tr '\n' ' ')"
grep -E '^PTXAS' $R/batch-gates-$TAG.log | sed 's/^/CHAIN /'
if grep -q '^GATES ptx rc=0' $R/batch-gates-$TAG.log && grep -q '^GATES xtask rc=0' $R/batch-gates-$TAG.log \
    && [[ -s $G/product/SHA256SUMS ]]; then
    t=$(date +%s)
    BUNDLE=$G/product ARMS_FILE="$ARMS" CHECKS_FILE="$CHECKS" EVIDENCE_ROOT=$RT/evidence/flag-batch-galaxy-20261107-$TAG \
        GPU_LOCK_WAIT=600 CHECK_REPEATS=${CHECK_REPEATS:-1} bash $S/${HARNESS:-flag-batch-qual.sh} > $R/flag-batch-$TAG.log 2>&1
    echo "CHAIN batch rc=$? s=$(( $(date +%s)-t ))"
    grep -E '^BATCH (op|san)' $R/flag-batch-$TAG.log | sed 's/^/CHAIN /'
else
    echo "CHAIN batch skipped: no bundle"
fi
echo "CHAIN_DONE"
