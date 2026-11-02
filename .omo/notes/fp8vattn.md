# FP8 verify attention candidate

Base HEAD: `40bf99b2637bb995298ed74c6b89afc9c837f71f`.
NInfer pin: `2c94555b8a74c3feff25df8a50b767c22961e559`.

## Attribution result

The target verify partial-plus-merge gap is **0.035136 ms/round**, not
0.76 ms/round. The 17.07 versus 16.31 ms whole-round comparison cannot be
attributed wholly to attention. The mapper accidentally classified FP8
attention as quantization because its argument type contains
`QuantizedCausalCacheView`; natural merge went into `other`. Both are fixed.

| Target verify entry | Calls | Total ms | ms/round |
| --- | ---: | ---: | ---: |
| Ours `fp8_kv_verify_v2_kernel_position` | 1424 | 34.611774 | 0.388896 |
| Ours `fp8_kv_verify_v2_merge` | 1424 | 3.916608 | 0.044007 |
| NInfer `fp8_kv_grouped_mma_kernel`, `Fp8KvGroupedMmaSchedule<5,8,64,1,true>` | 1312 | 27.336031 | 0.333366 |
| NInfer `causal_natural_merge_kernel`, five-row grid | 1312 | 5.280863 | 0.064401 |
| Ours sum, 89 rounds | 2848 | 38.528382 | 0.432903 |
| NInfer sum, 82 rounds | 2624 | 32.616894 | 0.397767 |

Exact demangled signatures, graph IDs, launch geometries, and split counts
are retained in `fp8vattn-gates/attribution.json`. Ours has 88 five-row rounds
and one four-row final round, each with 16 partial/merge pairs. Draft and
teacher are excluded. NInfer fuses append into the partial; our separate
append is not included, so the arithmetic-family scope is not an identical
instruction boundary.

The original `ninfer-nsys-mtp4-8192-20261029/fp8.sqlite` has 14,516 visible
kernels and zero graph-node kernels. Attribution instead uses the complete
`ninfer-nsys-node-mtp4-8192-20261029/fp8.sqlite`, paired with our
`ours-nsys-verify-mtp4-8192-20261029-DxJYXx/fp8.sqlite`.
Both are under `/data/parity4-evidence-20261025`. The CPU-only reproducer is
`crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/fp8-verify-attention.py`:

```bash
VERIFY_WINDOWS='{"ours":[62857456415,64417107500]}' python3 fp8-verify-attention.py \
  ours=/data/parity4-evidence-20261025/ours-nsys-verify-mtp4-8192-20261029-DxJYXx/fp8.sqlite \
  ninfer=/data/parity4-evidence-20261025/ninfer-nsys-node-mtp4-8192-20261029/fp8.sqlite
```

Use Python 3.10 or newer. The workstation's system Python 3.9 cannot run
the existing attribution dataclass; the successful run used Homebrew Python.

## Schedule and selected repair

The promoted FP8 path already implements all three BF16 repairs: grouped
MMA with two QK producer warps, a live partition capped at 42 splits on
170 SMs, and a parallel natural merge. Its merge is already faster in this
trace. Replacing these with the BF16 schedule would be an unjustified
arithmetic change, not a missing FP8 repair.

The remaining faithful candidate changes V-loader granularity from two to
eight channels. NInfer does this at
`src/ops/softmax_attention/kernels/causal/fp8/grouped_mma.cuh:430-445`.
The new `MESH_SPECIALIZE_KV_FP8_VERIFY_VECTOR=off|on` is default off and
requires the existing v2 path. On selects
`fp8_kv_verify_vector_kernel[_position]`, uses the same 256-thread block,
78,592-byte shared layout, live partition and natural merge, and reports
`kv_fp8_verify_vector` in the execution report. K stays FP8 through QK;
Q/K scales multiply scores after MMA. V becomes FP16 in shared memory
before PV, with the same represented FP16 scale and FP16x2 multiplication.

The vector load reads an aligned eight-byte span, the four conversions
produce the same eight FP16 values, and the vector store writes a unique
aligned sixteen-byte span. The existing CTA barrier publishes the values
before PV. No arithmetic, ownership, or barrier ordering changes. EXACT
is the intended contract, enforced by the operator check rather than
assumed from source alone. A speedup is unmeasured; the available kernel
gap bounds the likely whole-round impact.

Full source references and schedule details are in
`crates/mesh-specialize/KNOWLEDGE/findings/fp8-verify-vector-20261030.md`.

## Compatibility and validation

The patch owns FP8 files, the mapper/reproducer, one knowledge finding, and
its assembly inventory entry. It does not touch `attention_split_mma.rs`,
`verify_attention_mma*`, or the shared merge implementation.
`git apply --check` passed against fresh archives of both base HEAD and
base HEAD plus `.omo/notes/vattn.patch`. No index operation or commit ran.

Carrack validation uses only `RT/helper-fp8vattn`, an archive of the pinned
HEAD plus this patch, `CARGO_TARGET_DIR=RT/tmp/target-fp8vattn`, and
`flock /tmp/mesh-specialize-build.lock`. `RT` is
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025`.

- `cargo fmt --all --check`: passed.
- `just with-lld cargo test -p mesh-specialize --lib`: 1829 passed,
  zero failed, one existing ignored test.
- `just with-lld cargo check -p mesh-specialize -p xtask`: passed.
- `just with-lld cargo clippy -p mesh-specialize -p xtask --all-targets -- -D warnings`: passed.
- Release xtask and SM120a NVPTX builds: passed, using the absolute
  nightly-2026-09-25 toolchain recipe from `RT/inputs/headbundle2.sh`.
- Parent-runner/build-script `bash -n` and both Python modules' py_compile:
  passed. Rust selector LSP diagnostics: no errors. Shell/JSON language
  servers are unavailable; syntax checks cover the scripts.

Full logs are in `.omo/notes/fp8vattn-gates/`; remote bundle and assembler
receipts are in `RT/helper-fp8vattn-gates/`. Existing manifest warnings and
unrelated NVPTX warnings are retained, not suppressed.

Offline ptxas on the same launch-bound-prepared PTX used by the driver
exited zero. Both vector partial entries use **172 registers, zero stack,
zero spill stores and zero spill loads**. Both default v2 partials use
168 registers with zero stack/spills. The unchanged merge uses 40 registers,
2048 static shared bytes and zero stack/spills. Partial dynamic shared memory
is 78,592 bytes. `probes.ptx` preserves the two generated-PTX register caps
from `headbundle2.sh`; `prepared/transformed.ptx` records driver transforms
including the candidate's 232-register ceiling. `SHA256SUMS` binds the bundle.

GPU0 was not touched and its lock was not acquired. GPU operator execution,
sanitizers, captured graph replay, model determinism, quality, and timing
are **not run**. Miri cannot interpret NVPTX assembly.

## Parent execution

```bash
EVIDENCE_ROOT=/data/parity4-evidence-20261025/fp8vattn-NEW-RUN \
  bash RT/helper-fp8vattn-gates/fp8vattn-run.sh
```

Expand `RT` to the absolute path above. The script requires a fresh absolute
`EVIDENCE_ROOT`, holds `/tmp/mesh-specialize-gpu0.lock`, and first runs the
independent FP8 operator check. The established 0.02 maximum and 0.002 mean
absolute tolerances are unchanged; the candidate additionally must match
v2 BF16 and FP32 bits. Five-row 512/8192/32767 cases are included.

Only after that gate passes, it runs seven alternating off/on FP8 MTP4
pg19-8k pairs with 256 output IDs, capacity 40960, default noncanonical
stack and raw-ids-v2 timing. It records verify phase ms/round, total wall
ms/round, round counts and all IDs. Cross-arm exact IDs and within-arm
determinism are mandatory. These host phase timings are not Nsight kernel
timings. The script is not an NLL or sanitizer qualification.
