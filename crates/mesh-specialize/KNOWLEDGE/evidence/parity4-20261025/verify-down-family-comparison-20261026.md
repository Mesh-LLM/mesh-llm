# FP8 down verify projection-family comparison

The current pinned shape ledger identifies a concrete dispatch difference:
NInfer's FP8 residual down at N5120/K17408 uses sliced-K capacity8/eight warps/
two stages for T2..5, while the Rust generic verify path selects token-packed
SIMT for T2..4. This diagnostic compares the two existing projection entries,
not a newly written kernel or a replacement runtime selector.

`verify-fp8-down-family-check` runs T2/T3/T4 at full N5120/K17408 with identical
deterministic mixed-sign BF16 activations, E4M3 weights and BF16 row scales.
Each family runs twice into poisoned BF16/FP32 outputs. Every output must be
finite and repeat-identical, BF16 must equal RNE of raw FP32, no output may stay
unwritten, and suffix guards must remain intact. Eight selected rows across the
full channel extent are checked against the existing independent FP64 decoded
projection oracle. Existing operation-depth bounds remain K/32+7 for SIMT and
K/8+5 for sliced-K, with FP32 epsilon 2^-23 and the FP64 oracle term.

Differing accumulation bits are retained as counts. This is a CHANGED arithmetic
comparison, not an EXACT candidate. The checker does not fuse the residual add,
use actual model operands, certify full model quality, or compare a running
NInfer binary. Those limitations remain explicit in the output report.

After both numerical comparisons for a shape pass, full mode records seven
alternating CUDA-event pairs with persistent identical operands, one untimed
warmup per arm and sixteen launches per event interval. Allocation, upload,
readback and context synchronization are outside those intervals. Safety mode
omits only timing, leaving the numerical checks intact. JIT resources and
actual kernel names are retained; no speedup is inferred from the family name.

Source and registration are implemented. The first Linux check found an
overly private callable entry; its visibility was corrected within the kernel
owner. Linux check, warning-denying engine and runner Clippy then passed.
Native validation subsequently passed all four independent-reference tests,
check, warning-denying Clippy and the supported tools build.
`verify-down-family-native-gates.json` binds the actual log and bundle hashes.
The three-shape numerical and paired-event batch is queued. Actual operator
checks, strict sanitizers and paired-statistical adjudication remain unrun.
Runtime defaults and selectors are unchanged. Any later
candidate must separately pass actual fused-operation, quality, acceptance and
request-performance gates before promotion.

CPU-only assembly of the exact queued PTX passed for all four entries with
ptxas 13.4.92 and target sm_120a. SIMT T2/T3/T4 use 38/40/46 registers and
zero barriers or static shared memory. Sliced-K uses 48 registers, one barrier
and 32768 bytes static shared memory. All four have zero stack bytes and zero
spill stores or loads. `verify-down-offline-resources.json` retains exact PTX,
script and artifact hashes; adjacent raw logs retain the compiler output.
These are offline compiler resources, not driver JIT or achieved occupancy
measurements. They establish neither a numerical pass nor a speed advantage.
