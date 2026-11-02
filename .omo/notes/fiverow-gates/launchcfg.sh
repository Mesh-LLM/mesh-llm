#!/bin/bash
# Launch configuration of the five-row GDN QKV/Z and attention QKV projection kernels
# (read-only sqlite queries on immutable nsys captures).
set -euo pipefail
cd /data/parity4-evidence-20261025
for kv in bf16 fp8; do
  for f in ours-nsys-verify-mtp4-8192-20261029-DxJYXx/$kv.sqlite ninfer-nsys-node-mtp4-8192-20261029/$kv.sqlite; do
    echo "== $f"
    sqlite3 -header -column "file:$f?mode=ro" "
      SELECT s.value AS name, k.gridX, k.blockX, k.registersPerThread AS regs,
             k.staticSharedMemory AS ssm, k.dynamicSharedMemory AS dsm,
             k.localMemoryPerThread AS lmem, count(*) AS n,
             round(avg(k.\"end\"-k.start)/1000.0,3) AS mean_us
      FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
      WHERE s.value IN ('fp8_a16_small_t_w16s1','fp8_a16_small_t_w16s1_pair','fp8_a16_sliced_k_mma_kernel')
      GROUP BY 1,2,3,4,5,6,7 ORDER BY n DESC LIMIT 12;"
  done
done
