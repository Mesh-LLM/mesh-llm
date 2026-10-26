# C8 pipeline offline resources

CPU-only ptxas 13.4.92 assembled the current C8 control and inactive pipeline
from the exact queued PTX, with no register-cap override. Both entries use
48 registers, a 32-byte stack frame, and zero spill stores/loads. Control
static shared allocation is 17,408 bytes; pipeline allocation is 33,792 bytes.
The source-declared control staging area alone was 16,896 bytes, so source
array sizes must not be substituted for the compiled total allocation.

The pipeline disassembly contains next-tile `LDGSTS` operations beginning at
0x0fc0, their `LDGDEPBAR` at 0x1880, current-tile MMAs at 0x1b70 through 0x2220,
then `DEPBAR.LE` at 0x22e0 and the publication/reuse barrier at 0x2300. Current
C8 instead begins its next-tile copies after its MMA sequence and a barrier.
This establishes that the intended source scheduling survived offline code
generation. It does not establish achieved overlap or a speedup.

Cubin, full disassembly and compiler-log hashes are retained in the JSON receipt;
the raw compiler logs and exact invocation script accompany it. No CUDA driver
context, kernel launch, service operation or GPU lock was used. The active
quality run was not interrupted. Driver JIT resources, residency/occupancy,
exact device outputs, sanitizers, event ratios, actual operands and model
quality/performance remain separate pending gates. The candidate stays inactive.
