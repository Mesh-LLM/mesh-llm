# Graph synccheck rc11 diagnosis — 2026-10-15

- Baseline ran synccheck at 8192 input, BF16, capacity 16384, output 16, with `--print-level info`.
- Speculation off/graphs auto, speculation off/graphs off, and MTP4/graphs auto all returned rc0 with 0 errors; the no-sanitizer control also returned rc0.
- Graph execution was confirmed: graph-off captured once and launched 16 times; MTP4 made 5 verify launches over 2 verify graphs.
- This baseline does **not** reproduce rc11.
- Historical qcache rc11 was a target SIGSEGV (coredumpctl 2401829), `SEGV_MAPERR` at `0x1c1`, in `libcuda.so.615.71.09+0x3245c9`.
- Stack: `forward_verify_graph` → `GraphExec::launch` → `cuGraphLaunch` → `libsanitizer-public.so` → `libcuda.so`.
- This is a host-side crash during instrumented verify-graph launch, not a sync error or OOM.
- The qcache crash cause is unresolved: possible driver/sanitizer behavior or a candidate graph-lifetime issue.
- Inspect `driver_graph.rs:472` and `stream_forward/verify_graph_exec.rs` next.
- Teacher and FP8 v2 rc11 runs are probably the same pattern, but their attribution is unconfirmed; no core confirms it.
- The receipt logs and run JSON are retained here; `historical-core-info.txt` was omitted (10,051 bytes) and its digest is in `raw-manifest.txt`.
