# Fresh authenticated Rust PTX reproduction

Parent rebuilt device PTX from the authenticated original archive with the
pinned nightly Rust toolchain, using the original repository-supported
`just with-lld` NVPTX command and the exact three mandatory transformations.
No GPU, C++, nvcc or CMake device implementation was introduced.

The first fresh attempt failed101 because its empty offline Cargo home lacked
`rustc-literal-escaper`. Parent retained that failed root and original log, then
verified the existing pinned package cache and retried in a fresh root without
network access. Selected build-std cache/compiler/core inputs were hashed and
rechecked; complete system/toolchain attestation is not claimed.

Successful root `R/device-ptx-rebuild-v2`, monitor
`mon_5P7KVTH2RMF5R0GA` / `bash_120`: actual build, transform, comparison,
postcheck and wrapper exits are all0. Parent rechecked its full receipt inventory
and read byte_equal=true. Original artifacts and failed roots remain unchanged.

```text
archive d056c6432f7dba427c56d1c9bdb973d6b36176f6f88fa36e4edb7ef0ba8230e0
raw PTX 7ce9f4385273127dbbf04cecf08870618eb93b9f510315efd0483bd66914dd86
transformed PTX 11ec23f17c0ba71b1aa34a0f3e9894d02cbddec639d29bf662f18afa5d0f0d8a
receipt c52f16e298f51a476fbb41192c335e2d5dbdd74dbb42d12e52fc882bce79f16c
producer 4fb14df3be08005fff9ff75d28a81888f999cf6a9e17fdca76129daf21d3bbae
```

The newly produced transformed file equals the reused v7/v13 product PTX in
both digest and direct byte comparison. This supplies a new authentic device
build receipt and source join, not the missing historical outer-shell exit.
The actual compiler version, source and commands are retained; seven existing
device compiler warnings and linker fallback remain reported. Local receipts
are under `/tmp/ulw-ninfer-resume-20261102.lvBlne/device-ptx-rebuild-v2-evidence`.
Runtime correctness, sanitizer coverage, quality and performance remain separate
gates; reproducible code generation alone cannot satisfy them.
