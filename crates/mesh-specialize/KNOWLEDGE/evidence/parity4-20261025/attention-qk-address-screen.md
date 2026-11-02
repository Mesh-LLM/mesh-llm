# FP8 prompt QK address screen

Status: offline code-generation screen passed; product patch unapplied and device
qualification pending. No model timing, numerical equivalence, or safety pass
is claimed.

The candidate precomputes four FP8 lane bases per Q/K operand before the key
loop, then uses immediate offsets in the existing x4 loads. The address proof
checked 6,144 Q and 24,576 K addresses across three arena origins, all eight
warps, 32 lanes, eight contraction steps, and four paired K row offsets. Equality,
alignment, and bounds passed; a malformed high offset was rejected at step 4.
QK preload order, accumulator order, PV, scale arithmetic, shared layout, and
barriers are unchanged by the proposed source delta.

## Offline result

Carrack evidence directory:
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/qk-source-d712-address/out`.
The build used a separate archived d712 source tree plus four candidate files,
the pinned nightly, SM120a, the serial build lock, and the same three PTX
packaging transformations as the frozen bundle. Both PTX files were assembled
with `ptxas --gpu-name sm_120a --verbose` and disassembled with `nvdisasm`.
The script exited 0 and every `SHA256SUMS` entry verified.

Counts below cover whole entry bodies, not only the QK loop. IADD includes
IADD3 variants. All entries have zero stack, spill stores, and spill loads.

| Producer | Registers, old/new | MOV, old/new | IADD, old/new | LDSM, both | QMMA, both |
| --- | --- | --- | --- | --- | --- |
| v2 | 254 / 244 | 225 / 229 | 84 / 78 | 104 | 64 |
| v3 | 255 / 254 | 254 / 257 | 104 / 93 | 104 | 64 |
| v3 vector I/O | 255 / 254 | 253 / 251 | 104 / 93 | 104 | 64 |

These observations justify a separate-module operator comparison. They do not
prove fewer instructions on the critical path, improved occupancy, driver-JIT
resources, or lower model prefill cost.

## Artifact identities

| File | SHA-256 |
| --- | --- |
| `frozen.ptx` | `11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a` |
| `candidate.ptx` | `c99c8be8b9992d860099e2b1ee4e4a4c186f8fc51ae18c8e6d2e1dce3569ecf0` |
| `comparison.txt` | `698f365b20b558409051fdcbb7ac990fbb615c1f6f052a56fd490b2c40f49d62` |
| `SHA256SUMS` | `faf33defb0d0f2dc5b631007216344b673a0a20fd3d72b3e23b0db79a523255f` |

The unapplied patch and CPU proof are in
`.omo/notes/attention-qk-bases.apply_patch` and
`.omo/notes/attention-qk-address-proof.py`. The screen script is
`.omo/notes/attention-qk-codegen.sh`. The screen script, four overlay files,
frozen archive, and kernel hashes are retained with the remote build inputs.

## Required next gate

Load frozen and candidate PTX as separate modules in one context. Compare each
v2/v3/VIO producer with its own old entry over identical poisoned buffers and
inputs, preserving the independent FP64 oracle and exact work/raw/BF16 planes.
The existing v3-versus-VIO comparison cannot certify this change because both
producers share the changed QK helper. Keep this experiment separate from the
frozen d712 matched matrix. Sanitizers and alternating model comparisons remain
required before applying or promoting the product patch.
