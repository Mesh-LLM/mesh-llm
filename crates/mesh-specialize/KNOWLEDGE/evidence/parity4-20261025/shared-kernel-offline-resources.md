# Offline shared-kernel compiler resources

The exact loader-prepared PTX compiled with ptxas 13.4.92 for sm_120a, without
a global register cap. The exporter reports `cuda_loaded=false`. This command
did not create a CUDA context or execute kernels. Source/PTX, compiler output,
resource report, and cubin hashes are bound in
`shared-kernel-offline-resource-summary.json`.

| Entry family | T1 registers | T2 | T3 | T4 | T5 |
| --- | --- | --- | --- | --- | --- |
| Shared ordinary SwiGLU | 47 | 96 | 128 | 168 | 168 |
| Shared ordinary down | 48 | 95 | 127 | 167 | 165 |

All ten entries have zero stack and zero spill loads/stores in the ptxas log.
The offline resource report includes 1024 shared bytes for these entries even
though their source declares no shared storage. Preserve that reported number;
do not relabel it as application-declared shared memory or a driver JIT result.
Register usage is observed, but its occupancy or throughput effect is not.

The vector FC uses 107 registers and zero stack, versus 48 registers and a
32-byte stack for current C8, and 40 registers with a 128-byte stack for old
R64T128. These entries have different algorithms and shared allocation sizes.
The vector candidate is not superior merely because it removes the old stack.
Actual operator correctness, driver resources, paired event timing, model
request timing, and safety remain separate queued evidence.
