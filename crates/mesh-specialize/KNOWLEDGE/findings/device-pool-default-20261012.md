# Device allocation pool becomes the default

Status: Default since 2026-10-12 (`MESH_SPECIALIZE_DEVICE_POOL=off` restores driver frees).
GPU: RTX 5090 (Carrack GPU0), SM120a. Model: Qwen3.8-27B NVFP4.
Evidence: `KNOWLEDGE/evidence/device-pool-default-20261012/` (w22 run, `w22.sh`).

The pool was opt-in (stream-mtp-device-pool-20261011.md) until it was checked
outside MTP. w22 compared default against pool-on for every non-MTP path:

| Path | default | pool on | md5 |
| --- | --- | --- | --- |
| Prefill pg19-512 | 10,669 tok/s | 10,663 | e5ae2afa both |
| Prefill story-128 | 3,789 | 3,788 | 83ec6843 both |
| Decode pg19-512 / story-128 | 72.48 / 72.67 | 72.48 / 72.66 | 9969b648 / 075581b5 both |
| Chunked wiki-2k | ~11,942 | ~11,941 | f5bed0c4 both |
| Chunked pg19-8k | ~10,596 | ~10,597 | 81a4a05a both |

MTP4 with the pool had already matched default tokens (w9-w21 runs) and was
6.7-8% faster than pool off (w8).

Sanitizers with the pool on (compute-sanitizer, OUT=16): memcheck, synccheck
and racecheck over decode without graphs, decode with graphs, MTP4 pg19-512,
prefill pg19-512 and chunked wiki-2k. All 15 runs exited 0 with 0 errors and
0 race hazards (`w22-san-20261012/summary.tsv`).

Rule: per-op buffers on the legacy default stream are safe to recycle without
`cuMemFree`'s implicit sync; keep explicit-stream and graph work on persistent
arenas.
