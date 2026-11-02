# Final gate receipt

All commands exited 0 in the isolated Carrack HEAD archive under the build lock.
Final logs: `helper-schedprefix/tmp/gates-Tg3LUOEQ`.

- Formatting: passed.
- Library: 1826 passed, 0 failed, 1 existing ignored test.
- xtask request sequence: 1 passed.
- xtask technique runtime: 12 passed.
- Clippy for mesh-specialize and xtask, all targets, warnings denied: passed.
- xtask executable build: passed.
- Reference adapter build: passed.
- Shell syntax: passed.
- Patch dry-run against archived HEAD: passed for all 22 files.
- Touched Rust files: below 1000 lines; largest are stream_forward.rs 992 and kernels.rs 986.

Patch SHA256: `e64a07a9707834cf68e2f60b1e230d7a3497c4629275ea0df4ef4423564cc1fe`.
Adapter SHA256: `9ff665b60e1f66d02e51c15b31b26140d01749ed3e14209ce9b71722f9b3c3a5`.

No GPU execution or GPU0 lock acquisition occurred. The parent-only runner is unrun.
Manifest warnings and the linker wrapper mold notice predate this change.
