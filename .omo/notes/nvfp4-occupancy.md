# NVFP4 default verify occupancy gate

2026-10-30. CPU-only preparation for Fable item 6. No kernel changes, GPU
queries, CUDA execution, GPU lock acquisition, or git index operations were
performed. The parent runs `.omo/notes/ncu-nvfp4-run.sh` on Carrack.

## Finding that changes the proposed experiment

The two NVFP4 entries actually selected by the default verify round both
assemble to **64 registers/thread**, with no stack or spills. The 233-register
T5 figure belongs to the canonical exact shared-token implementation, not
the default path whose 3.67/2.13 ms timings Fable item 6 quotes. Combining
those resource counts and timings gives a false diagnosis.

The default SwiGLU kernel already stages activations in shared memory and
uses sliced-K BF16 tensor-core MMA. The default down kernel uses SIMT with
two output rows per warp. A 128-register cap cannot increase occupancy of
either 64-register entry. Keep the measurement gate, but do not authorize
the proposed register-cap rewrite from the strategy table alone.

## Measured static resources and provenance

CPU assembly on Carrack used `/opt/cuda/bin/ptxas`, CUDA 13.4,
V13.4.92, build `cuda_13.4.r13.4/compiler.38855100_0`. Command exited 0:

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
/opt/cuda/bin/ptxas -v -arch=sm_120a \
  --entry nvfp4_swiglu_small_t_w8s2_ninfer_silu,nvfp4_verify_down_add_v2 \
  "$RT/head-bundle-a5e57a21db/probes.ptx" -o /dev/null
```

Relevant verbatim output:

```text
ptxas info    : Compiling entry function 'nvfp4_verify_down_add_v2' for 'sm_120a'
ptxas info    : Function properties for nvfp4_verify_down_add_v2
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 0 barriers
ptxas info    : Compiling entry function 'nvfp4_swiglu_small_t_w8s2_ninfer_silu' for 'sm_120a'
ptxas info    : Function properties for nvfp4_swiglu_small_t_w8s2_ninfer_silu
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 64 registers, used 1 barriers, 25600 bytes smem
```

Bundle SHA256, checked remotely without running its binary:

| File | SHA256 |
|---|---|
| `head-bundle-a5e57a21db/probes.ptx` | `6f6fce4c6b76e14612d57aaffe813baf08cdde36caeff65e5efdbb87c47f7799` |
| `head-bundle-a5e57a21db/xtask` | `9c7543cc0bc251f50380db69db973ca28bd1f4ebd7785dba1d0fb4cee21536ff` |

The script enforces these fingerprints. It does not silently profile a newer
bundle. Driver PTX JIT need not produce the same allocation as offline
ptxas 13.4. LaunchStats is the authority for the code actually executed.

The reattribution inventory at
`crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/verify-round-reattribution-20261030.md:351`
lists exactly these two our-side NVFP4 entries, each 5,488 calls over 98 BF16
rounds, or 56 calls/round. FP8 KV has the same two entries and 56 calls/round.
The other eight target MLP layers are FP8. Native MTP Q4/Q8 projections,
prefill A4 kernels, and NInfer's quantizer are not additional default target
NVFP4 verify entries. Tail token counts share these symbols; they are not
separate T2/T4 entry names.

Dispatch and load ownership, under `crates/mesh-specialize/`:

- `src/kernels/cuda/stream_forward/verify_schedule.rs` chooses SwiGLU's
  256-thread block and eight output channels/CTA.
  `src/kernels/decode_codegen.rs:106` selects the NInfer SiLU symbol.
- `src/kernels/cuda/stream_forward/verify_schedule/epilogues.rs` chooses
  down v2, grid `channels/8`, block 128. Both launch with zero dynamic smem
  through `stream_forward/ops.rs:145`.
- `kernels/nvptx/a16_verify/nvfp4.rs` owns the SwiGLU two-stage pipeline.
  `common.rs` stages eight BF16 token columns, masking unused columns;
  `down_add_v2.rs` owns down's two-row, single-FMA-chain arithmetic.

## Occupancy, including finite-grid limits

Use CC 12.0 limits, not datacenter Blackwell: 65,536 32-bit registers/SM,
48 resident warps, 1,536 threads, 32 CTAs, up to 128 KiB shared memory/SM,
99 KiB addressable per CTA. The device assumption is RTX 5090, 170 SMs.
These are hardware limits, not fresh device measurements.

For a full SM, resident CTAs are the minimum of register, thread, smem,
barrier, and block-count limits, with whole CTA/warp allocation. At exactly
64 registers/thread, the usual warp register allocation rounding does not
change the arithmetic below.

| Selected entry | Grid | Threads/CTA | Registers/thread | Static/dynamic smem | Register CTA limit | Thread CTA limit | Ideal resident CTAs, warps | Theoretical occupancy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nvfp4_swiglu_small_t_w8s2_ninfer_silu` | 2176 | 256 | 64 | 25,600 / 0 B | 4 | 6 | 4, 32 | 66.67% |
| `nvfp4_verify_down_add_v2` | 640 | 128 | 64 | 0 / 0 B | 8 | 12 | 8, 32 | 66.67% |

The SwiGLU row assumes a sufficiently large shared-memory carveout. At
128 KiB, smem alone admits five CTAs before reservations, or four with a
1 KiB/CTA reservation. Registers still limit it to four. A 100 KiB carveout
plus that reservation admits only three, or 24 warps and 50% occupancy.
Record actual allocated shared memory, carveout, register allocation, and
`launch__occupancy_limit_*` from LaunchStats/Occupancy; do not assume the
maximum hardware carveout was selected. No resource prediction here is a
substitute for that check.

The down grid is more important than its resource ceiling. Only 640 CTAs
exist for 170 SMs, averaging 3.765 CTAs and **15.059 warps/SM**, at most
31.37% of the 48-warp machine before startup/drain imbalance. It is less
than half a full eight-CTA occupancy wave. More register capacity would not
create more CTAs. SwiGLU has 2176/680 = 3.2 resource-capacity waves at four
CTAs/SM; the final wave has 136 CTAs. At equal CTA duration, its coarse
wave-quantization efficiency is 80%, although real scheduling is not four
perfectly synchronized waves.

For comparison only, 233 registers gives the continuous quotient
65536/(233*32) = 8.79 warps, **not 8.79 schedulable resident warps**. The
canonical 256-thread T5 kernels fit one CTA, eight warps, 16.67% theoretical
occupancy. Reducing their allocation to 128 can fit two CTAs, 16 warps,
33.33%, if smem permits. That is a different experiment from this default
bundle gate.

## Little's law and bytes in flight

Assume 1.79 decimal TB/s sustainable device bandwidth and 600-800 ns
effective DRAM latency. Both are modeling assumptions, not ncu results.

```text
required outstanding bytes = bandwidth * latency
device: 1.79e12 * [600e-9, 800e-9] = [1,074,000, 1,432,000] B
per SM: divide by 170 = [6,318, 8,424] B = [6.17, 8.23] KiB
per resident warp at 32 warps/SM = [197, 263] B
per warp at down's finite-grid average 15.059 = [420, 559] B
per warp at canonical eight warps/SM = [790, 1,053] B
```

For 88% of the bandwidth target, the demand is 5,560-7,413 B/SM. Cache hits,
unequal memory-controller load, and transaction overfetch change the actual
requirement. Occupancy alone cannot measure outstanding requests.

Source-derived load envelopes give useful comparisons, not observed MLP:

- SwiGLU has 16 weight rows, a 512-value K group, and 9/16 byte/value
  including one scale byte per 16 weights. One stage therefore contains
  4,608 weight bytes/CTA. Two stages and four resident CTAs give a
  **36,864 B/SM staged-weight envelope**, 4.38-5.84 times the demand above.
  Even one group per CTA is 18,432 B/SM. With three CTAs these numbers are
  27,648 and 13,824 B. Completed smem data is not outstanding DRAM data:
  barriers, `wait_group`, instruction issue, and consumption may leave
  only a fraction in flight. Live activations add 5*512*2 = 5,120 B/group;
  the allocated eight-column activation tile is 8,192 B/group.
- Down loads two rows per warp, 16 values per lane and phase. That is
  32*2*(8 code + 1 scale) = **576 useful weight B/warp/phase**. Its
  whole-grid phase envelope is 640*4*576/170 = **8,674 B/SM**. If just one
  row's code load is outstanding, 256 B/warp yields only 3,855 B/SM;
  both rows' codes yield 7,710 B/SM before scales. Thus the one-phase
  envelope barely clears the 800 ns requirement, and serialized loads or
  lane/sector inefficiency can matter even with 64 registers. Activations
  are reused across rows and warps; counting every activation request as
  new DRAM traffic would overstate bandwidth demand.

The historical 81%/70% figures also mix units. The shapes imply
100,270,080 B for gate+up and 50,135,040 B for down including scales,
equivalent to 95.625/47.8125 MiB. The reattribution means are
65.526857/38.081268 us per call. Dividing those byte counts by time gives
1.530/1.317 decimal TB/s, **85.49%/73.55%** of 1.79 TB/s. Dividing rounded
95/47 MiB numbers as though they were decimal MB gives the quoted lower
percentages. These are effective weight rates, not measured DRAM rates;
cache residency, sectors, activation traffic, and output traffic remain
unaccounted for. Reaching 88% effective weight bandwidth would save about
0.47 ms/round across 56 NVFP4 layers under this model, not a guaranteed gain.

## Parent execution and capture boundaries

Copy the script to Carrack through the parent's normal transfer path, then:

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/ncu-nvfp4-default-20261030-a \
  bash /path/to/ncu-nvfp4-run.sh
```

`EVIDENCE_ROOT` must be a new absolute directory with an existing parent.
The script takes `/tmp/mesh-specialize-gpu0.lock`, waits at most 30 seconds,
and exits 75 if busy. Queue it after the parent's current GPU work rather
than nesting it inside an already-held flock. A global GNU timeout covers
setup, replay, and export: TERM at 1140 seconds, KILL 15 seconds later.
This is a hard under-20-minute budget, not a claim that an untested GPU
capture is guaranteed to finish. Timeout means inconclusive, not rejection
of the kernel hypothesis.

Located executable: `/opt/cuda-12.8/bin/ncu`, version 2025.1.0.0,
build 35237751. `NCU=/absolute/path` can override it. `/opt/cuda/bin/ncu`
and `/usr/local/cuda/bin/ncu` did not exist during preparation. The script
checks all six required section identifiers against `--list-sections`.

The fixed workload is default target, BF16 KV, MTP4, pg19-8k, 64 retained
outputs, one repetition, raw-ids-v2, capacity 40960, auto decode/verify
graphs. Inherited `MESH_SPECIALIZE_*` choices are removed. No canonical or
experimental selector is enabled. Prefill uses four full 2048-token chunks
and cannot match the two filtered verify symbols. Native MTP uses other
symbols too.

The explicit six-output warmup has at most five target verifies because
the prompt supplies the first output and every round advances at least one
output. Each complete verify has 56 calls of each matched kernel. The
combined anchored regex therefore skips **896 matches = 8*56*2**, covering
all warmup and at least three measured rounds, then collects 16 matches,
eight launches per entry from the following steady round. Even ideal MTP4
acceptance requires at least 13 measured rounds for 64 outputs, so this
window is before the tail. Short warmup tail verifies can match fewer
entries, but still contribute whole 56-layer pairs when admitted; they do
not invalidate this conservative skip. Graph capture records nodes rather
than executing them. If the profiler or bundle violates these assumptions,
missing/wrong-grid profiles must not be treated as evidence.

Application replay with strict name/grid/block/context/stream matching
reexecutes the original workload for each counter pass. Node profiling is
explicit. This avoids repeatedly kernel-replaying a 50 MB down matrix that
can become unusually cache-hot in isolation. `--cache-control none` retains
the application's cache history and `--clock-control none` avoids changing
clocks under the parent. Replay still perturbs timing; never report its
host wall time as model performance. Collection deliberately samples eight
layers, not all 112 launches of a whole verify round, to bound replay work.

Outputs include `bf16.ncu-rep`, `bf16.json`, `raw.csv`, per-kernel
`summary.csv`, `sections.csv`, complete command/environment/tool versions,
input hashes, `ptxas.log`, `selected.cubin`, and profiler/export logs.
`NVFP4_NCU_COMPLETE` and exit code 0 require eight profiles of each entry,
correct grids, usable primary metrics, and the benchmark's 64-output
completion receipt. Permission failures such as `ERR_NVGPUCTRPERM`, driver
incompatibility, unavailable counters, unmatched application replay, or a
timeout are measurement failures. The script does not alter driver policy
or retry with a different workload.

## Decision rule

Use medians across the eight launches of each entry and retain their range.
The required thresholds below are engineering decision thresholds, not GPU
architectural constants. Apply them separately to SwiGLU and down.

1. Validate identity and LaunchStats first. A different register count,
   smem allocation, grid, or selected symbol requires recomputing the
   occupancy table. Do not transplant canonical T5 measurements.
2. Read achieved occupancy from
   `sm__warps_active.avg.pct_of_peak_sustained_active`; DRAM utilization
   from `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`; bytes/s
   from `dram__bytes.sum.per_second`; eligible warps from
   `smsp__warps_eligible.avg.per_cycle_active`. These spellings were checked
   with the installed CLI's CPU-only `--list-metrics` section metadata.
3. Nsight 2025.1 WarpStateStats supplies
   `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio`,
   a ratio per issue-active cycle, **not a percentage of active warps**.
   Define long-scoreboard dominance as the largest actual stall ratio and
   at least 40% of the sum of comparable stall ratios. Exclude `selected`
   and `not_selected` from that sum. Include barrier, short-scoreboard,
   wait, throttle, and other actual stall reasons. Inspect SchedulerStats
   alongside it; stall dominance with plentiful eligible warps can be
   hidden latency, not a bottleneck.
4. Pursue a memory-scheduling candidate only if DRAM utilization is below
   85%, long scoreboard dominates by that definition, eligible warps are
   below 1 per scheduler, and achieved occupancy is below **45% for
   SwiGLU** or **25% for down**. The lower down threshold respects its
   finite-grid ceiling near 31.37%. Low occupancy on its own is insufficient.
5. Authorize the original smem-activation/128-register-cap design only if
   the *executed* kernel also shows a register-imposed ceiling of at most
   16 warps/SM, allocation above 128, and enough grid work to use the extra
   CTAs. The CPU evidence predicts this branch will fail for both default
   entries. If it fails, abandon that specific default-path design.
6. If down is near its grid ceiling but long-scoreboard/eligible-warps
   criteria hold, investigate per-warp independent weight issue or a
   one-row-per-warp ownership design instead. If SwiGLU is limited by
   barrier/short-scoreboard or shared-memory throughput, investigate stage
   synchronization, not a register cap. Those are separate proposals;
   this task does not implement them. If DRAM is already at least 85%, or
   latency is hidden by other eligible warps, abandon occupancy-led work
   on that entry. Mixed samples or unusable metrics mean inconclusive.

## Candidate sketch and negative-evidence constraints

For a genuinely register-limited canonical T5 kernel, stage only the current
five-token BF16 activation phase, not the full activation matrix. A K512
phase costs 5*512*2 = 5,120 B/CTA; ping-pong costs 10,240 B. Load
cooperatively, preserve BF16 bits, wait before consumers read and before
slot reuse, and hold only the next packed activation operands in registers.
Keep weight decode, coefficient placement, per-row/token FMA order,
reduction order, SiLU, BF16 rounding, and residual alias reads unchanged.
Aim for naturally <=128 registers with zero spills; a compiler cap is a
final assertion/experiment, not the mechanism for removing live values.
Recompute allocation including barriers and smem before predicting two
resident CTAs. This sketch applies to the canonical implementation only
unless ncu overturns the default resource findings.

For the measured default SwiGLU, activation staging already exists. Its
25,600 bytes contain two stages of 4,096 code bytes + 512 scale bytes +
8,192 activation bytes. Packing five rather than eight token columns needs
careful ldmatrix mapping and zero-padding ownership; even success would
not remove the current 64-register ceiling of four CTAs. Do not claim
that the canonical sketch is new work for this entry.

For default down, a possible occupancy candidate maps one output row per
warp, four rows/CTA at 128 threads, doubling the grid to 1280 CTAs and
roughly 30.12 grid-limited warps/SM. Preserve each row's lane-owned K16
sequence, scale placement, and warp reduction exactly. It loses the
two-row activation reuse and adds traffic/instructions. Shared activation
staging or independent packed weight prefetch can be evaluated only if
the measured stall cause justifies that cost. Neither this mapping nor
extra prefetch is presumed faster.

Relevant prior failures, all retained:

- `KNOWLEDGE/evidence/parity4-20261025/nvfp4-shared-prefetch.md`: canonical
  T5 before prefetch used 165-168 registers, 16.7% occupancy; forcing
  SwiGLU to 128 spilled 844 B and was rejected. One-pair prefetch improved
  the canonical model path while raising T5 counts to 235/233. Those ncu
  DRAM figures were about 45-48%, not default-path 70-81%.
- `nvfp4-prefetch-depth2-negative.json` in the same directory: generic
  depth-2 changes regressed unrelated variants. Isolated SwiGLU T5 used
  247 registers, no spills, passed 75/75 bit comparisons, and improved its
  operator ratio to 0.944, yet BF16 request ratio was 1.0101 and decode
  ratio 1.0142, slower in all seven pairs. No depth-2 retry by assumption.
- `.omo/notes/ulw-ninfer-parity-20261029.md:52`: simt1 down T5 ratio 1.066
  versus exact shared, despite passing 75/75 oracle limits. T2 was 1.128,
  T3 0.995, T4 0.762. Source evidence is
  `/data/parity4-evidence-20261025/nvfp4-down-simt1-operator/score.json`.
  A simpler arithmetic chain was not enough at the MTP4 shape.
- `fp8-shared-register-cap-study.json`: 80-register cap spilled 48 B and
  helped N=6144 by 25-28% but hurt N=10240 by 13-16%. Cap64 had 332 B spill
  stores and was about twice as slow. Its 136 B local allocation is a
  different measure from spill-store traffic. Register caps are
  shape-specific, not a general occupancy fix.

Any future candidate must pass bitwise tests against its own current entry,
including T2..T5 and residual aliasing, plus sanitizer checks and alternating
unprofiled 64/256-output model A/B runs with equal IDs/acceptance. Require a
repeatable whole-request gain before promotion. An operator-only win is
explicitly insufficient given the depth-2 result.

## Validation performed and limits

Offline ptxas assembly passed. `bash -n` and ShellCheck passed on the final
script; the embedded CSV validator parsed successfully with Python's AST
parser. Installed ncu help, section identifiers, and metric identifiers
were checked without profiling. Bash language-server diagnostics were
unavailable because `bash-language-server` is not installed; no dependency
was added. GPU execution, runtime CSV schema validation, achieved occupancy,
and completion within the timeout remain for the parent. Both deliverables
are local files; no transfer or GPU run is implied.

References: [Blackwell tuning guide, occupancy](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy),
[Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html),
and [profiling replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html).

## Remaining parent steps

1. Copy `.omo/notes/ncu-nvfp4-run.sh` to Carrack and run it with a new absolute
   `EVIDENCE_ROOT` after current GPU work releases the lock.
2. Require exit 0 and `NVFP4_NCU_COMPLETE`; inspect profiler warnings and confirm
   eight launches per entry, expected grids, and usable counters in `raw.csv`.
3. Compare runtime register/smem allocations with the CPU table, then apply the
   per-entry occupancy, DRAM, eligible-warp, and stall decision rule above.
4. Record pursue/abandon/inconclusive separately for each entry. No kernel
   implementation is authorized by this preparation task; any candidate needs
   the correctness and unprofiled model A/B gates described above.
