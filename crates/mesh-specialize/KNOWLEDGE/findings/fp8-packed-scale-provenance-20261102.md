# Producer packed-scale candidate provenance

Status: isolated candidate only. No tracked device code or runtime default is
changed. Exact GPU operator, safety, native identity and matched timing gates
remain open. This evidence does not establish a speedup or C3 parity.

The source-backed candidate replaces adjacent BF16 weight-scale loads in
`kernels/nvptx/fp8_gemm_tail_producer.rs::stage_full` with an aligned 32-bit load
and the existing low/high BF16 unpack idiom. Full N256 tiles and even fragment
columns keep each pair in bounds; allocation alignment supplies 4-byte alignment.
The multiply order, raw output, guards and entry ABI are unchanged in source.

## Fresh source and build evidence

The parent ran `.omo/notes/rebuild-packed-producer.sh` on Carrack, Linux x86_64,
using the original authenticated archive and pinned nightly Rust toolchain.
The build uses `just with-lld`, offline Cargo cache, a fresh target directory,
and the three original PTX launch-bound transforms. No CUDA C/C++ or nvcc build
is involved. Original argv, allowlisted environment, selected tool/core hashes,
source inventories, compiler versions and actual exits are retained.

```text
original archive d056c6432f7dba427c56d1c9bdb973d6b36176f6f88fa36e4edb7ef0ba8230e0
reviewed producer 48d5879d0e4a2c927e8de0bac802c8be01eabedb21bd1a6b5a7d9d35f8535ebc
raw compiler PTX b3725a5ef2b1cb26f387e3bc876db51a610cf5d00355366dc3e9c3ab6dd5e9a9
transformed PTX 7dee5e4256eec66b0b1ed4013cb900272ffd9d0a80ad1a3628d4fbc03184d1dd
manifest 109c4fa13e74aeb52b7f84636b5d8c16ebde4a41f01a881e990c38b8763c64bc
receipt inventory ea988a4a887ef007a47d9212ad964f8dac339aeac0bee89a65aa10f085c88b76
```

The original 227-file device inventory is preserved except the reviewed producer
bytes; archive modes remain unchanged. Build, transform, comparison, postcheck
and wrapper all exited 0. The parent rechecked every receipt checksum and compared
the output byte-for-byte against the retained isolated candidate PTX.

The fresh root is `tmp/ulw-resume-20261102.sg9xp3/packed-producer-rebuild-v1`
under the Carrack parity worktree. The first isolated build lacked captured
command/environment receipts; it remains preserved and is not retrospectively
authenticated. `.omo/notes/verify-packed-device-source.sh` performs a separate
read-only source/artifact audit and reports that historical limitation explicitly.
The new build supplies fresh provenance, not recovered historical completion.
Full linker/system/registry bytes are not hermetically attested.

## Actual emitted instruction scope

Both retained PTX modules contain 329 entry functions. Literal comparison finds
the producer plus two entries with renumbered compiler switch-table symbols.
All three affected table declarations retain identical data, size and alignment;
after only those exact symbol-name substitutions, the producer is the sole
changed entry. The actual candidate PTX is retained without substitutions.

The producer's offline SASS has 0 U16 load sites and 40 plain 32-bit load sites,
versus 64 U16 and 8 plain 32-bit sites in the frozen control. Parent traced the
selected weight-scale ABI parameters through even-column addressing into a
single packed load and ordered low/high unpack/multiply consumers. These are
static instruction sites, not transaction counts or a performance result.
Offline ptxas reports 168 registers, 0 stack/spill bytes and 2 barriers. Driver-JIT
resources and runtime behavior require the separate GPU gates.

The existing operator fixture used unit scales and raw=null. A separate isolated
host now preserves those 16 cases and adds 16 signed nonuniform-scale/raw-enabled
cases. Its 1,941 host tests pass with 0 failures and 1 existing ignored test; fmt,
check, Clippy and the supported tools build pass. Those host results do not
replace per-target sanitizer coverage or matched model timing.

## Fresh GPU operator result

The parent ran the expanded operator fixture on Carrack GPU0 against the frozen
control PTX and the authenticated packed-load candidate. Both processes exited
0, and both reports contain all 32 declared cases with no BF16 or raw-FP32 bit
mismatches, no FP64 tolerance failures, intact guards and untouched disabled or
inactive raw planes. Each arm compared 327,208,960 raw FP32 values. The real
driver reports 168 registers, 0 local bytes and a 288-thread limit for both.

```text
fixture source 52d165cd60a60964020153cee664ae4a9a5ad64d04b2b28495e2987d0ccff897
control report 6149e493e2c963c6bab6c4909cd4b98fd61d268372df8fad142dacab47867272
candidate report 0ee3a0365acf7174978e6f7c93105feaecc6fa404aef70472470cc3c64d94280
collector summary a1f6d113a9b1174fe87b553b0d6ccc39c30afade49b035cfe84c4db4468adc03
```

The evidence root is `evidence/packed-scale-operator-polaris-20261102-v1` under
the Carrack parity worktree. Parent receipt hashes and original process exits
were rechecked; service/GPU/input postchecks passed and the collector's owned
cache was removed. This was an operator-only invocation. Sanitizers were not
run, per-target coverage remains pending, and `allqualified` is false. The
device candidate remains isolated; only the regression fixture is integrated.
