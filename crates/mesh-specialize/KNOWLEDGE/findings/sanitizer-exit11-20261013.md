# Graph-mode memcheck exit 11 is a kernel-name filter crash

Status: Resolved as a tooling defect. Evidence: `KNOWLEDGE/evidence/sanitizer-mtp-20261013/` (w69) and `KNOWLEDGE/evidence/fp8-prefill-large-20261013/w71-san-mtp-20261013/` (w71).

The handoff listed an unresolved exit 11 under compute-sanitizer on the graph-mode speculative path. The 2026-10-08 case used `--kernel-name regex=gdn_recurrent_ninfer`.

- w69, HEAD 26d5879f9: `san.sh CASES='mtp4-pg19 mtp4-pg19-nograph'` with `REGEX='native_mtp|attention_kv_append|attention_qk_prepare'`. Graph-mode memcheck exited 11 with `ERROR SUMMARY: 0 errors` and an empty output JSON. The graph-mode synccheck and racecheck runs and all three nograph runs were clean.
- systemd-coredump kept the core (`w69-memcheck-coredump.txt`). SIGSEGV (SEGV_MAPERR) in the main thread, inside `libcuda.so.1` called from `libsanitizer-public.so`, called from `cuGraphLaunch`, called from `GraphExec::launch` in `forward_verify_graph`. No CUDA error or memcheck report came from our kernels.
- w71, HEAD e70cc741c: the same case without a kernel-name filter, graph-mode memcheck: clean (exit 0, 0 errors). It was also clean with `MTP_DRAFT_PREFILL_KV=off,MTP_TEACHER_ROWS=serial`.

So memcheck's graph-launch hook crashes when a kernel-name filter is active. Without the filter the same binary and case are clean. Rule: don't pass `REGEX` to `san.sh` for graph-mode cases. Use it only for eager or chunked cases.
