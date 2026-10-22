# Device session-arena zeroing

Status: Implemented, local validation only. Carrack qualification pending.
Flag: `MESH_SPECIALIZE_SESSION_ZERO=host|device`, default `host`, parsed once per process (`kernels/session_zero.rs`). Class: EXACT.

Every request zero-filled the resident-state arenas with 1 MiB synchronous `cuMemcpyHtoD` uploads: 769 copies for the 643,850,496 B target arena plus the 160,962,816 B draft arena, measured at about 100-130 ms of per-request residual in the matched run.

What changed:
- `driver.rs` binds `cuMemsetD8_v2` and adds `Buffer::zero_at` and `Buffer::synchronize` (binding only).
- `resident_state.rs` routes `new_with_format` and `reset_mtp_request` through one `zero_ranges`. `host` keeps the old upload loop unchanged. `device` issues one memset per range on the legacy default stream, then one context synchronize, so the bytes are zero before return as before.
- `xtask specialize session-zero-check --ptx PATH --device N --output NEW_FILE` allocates arenas of both target sizes, fills them with 0xAB by upload, runs the host and then the device zero path, downloads and requires every byte to be 0. It reports `host_zero_ms` and `device_zero_ms` as informational synthetic timing, never model prefill or decode. The PTX argument is accepted for the shared probe signature and unused.

Behavior: with `host` (default) the code path is byte-identical to before. With `device` the arena bytes are zero either way.

Local validation: parser unit tests (default, invalid values, non-Unicode, process-fixed selection), fmt, clippy on host and x86_64-unknown-linux-gnu, `cargo test -p mesh-specialize --lib`. No GPU locally, so the device path is not executed here.

Carrack qualification pending: run `session-zero-check` (expect `all_passed: true`), then an A/B of per-request residual with `MESH_SPECIALIZE_SESSION_ZERO=device`.
