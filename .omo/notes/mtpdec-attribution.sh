#!/usr/bin/env bash
# CPU-only reproduction from immutable existing node-level Nsight databases.
set -euo pipefail
ROOT=/data/parity4-evidence-20261025
OURS=$ROOT/ours-nsys-verify-mtp4-8192-20261029-DxJYXx/bf16.sqlite
NINFER=$ROOT/ninfer-nsys-node-mtp4-8192-20261029/bf16.sqlite
query() {
    local db=$1 start=$2 end=$3 rounds=$4 pattern=$5
    sqlite3 -readonly -header -separator '|' "$db" "
        SELECT s.value AS kernel,k.gridX,k.gridY,k.blockX,COUNT(*) AS calls,
            SUM(k.end-k.start)/1000000.0 AS total_ms,
            SUM(k.end-k.start)/1000000.0/$rounds AS ms_per_round,
            AVG(k.end-k.start)/1000.0 AS mean_us,
            MIN(k.start) AS first_start,MAX(k.end) AS last_end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
        WHERE k.start >= $start AND k.end <= $end AND ($pattern)
        GROUP BY s.value,k.gridX,k.gridY,k.blockX ORDER BY total_ms DESC;"
}
printf '\nOURS_OLD_WINDOW\n'
query "$OURS" 74959677754 76773584655 98 "s.value LIKE '%native_mtp%'"
printf '\nOURS_CORRECTED_WINDOW\n'
query "$OURS" 74998054677 76773584655 98 "s.value LIKE '%native_mtp%'"
printf '\nNINFER_DECODE_WINDOW\n'
query "$NINFER" 8217388036 9728574903 90 \
    "s.value LIKE '%q8_a16%' OR s.value LIKE '%q4_a16_gemv%'"
printf '\nOURS_INITIAL_DRAFT_PREFILL_BOUNDARY\n'
sqlite3 -readonly -header -separator '|' "$OURS" "
    SELECT k.start,k.end,s.value,k.gridX,k.gridY,k.blockX
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
    WHERE k.start BETWEEN 74997800000 AND 74998150000 ORDER BY k.start;"
printf '\nREPORT_COUNTERS\n'
jq '.repetitions[0] | {draft_prefill_seconds,decode_total_seconds,
    speculation:(.speculation | {rounds,drafted,accepted,phase_seconds})}' "${OURS%.sqlite}.json"
jq '.repetitions[0] | {speculative,timings,engine_timing}' "${NINFER%.sqlite}.json"
printf '\nTRACE_SHA256\n'
sha256sum "$OURS" "$NINFER" "${OURS%.sqlite}.json" "${NINFER%.sqlite}.json"
