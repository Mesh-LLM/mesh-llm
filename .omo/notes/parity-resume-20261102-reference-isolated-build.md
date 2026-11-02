# Fresh isolated pinned reference scorer build

The parent built the existing NInfer comparator from authenticated pin
`2c94555b8a74c3feff25df8a50b767c22961e559` in the fresh owned root
`/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/ulw-resume-20261102.sg9xp3/reference-isolated-v1`.
The preserved service build and configuration were not modified.

Monitor `mon_60JXS4PD88DRE7Y2` / `bash_227` completed0. Actual
`configure.exit`, `build.exit`, `wrapper.exit`, and `postcheck.exit` are all0.
The wrapper used the actual existing `rtx5090-release` preset with an explicit
fresh binary directory, built only `ninfer-perplexity`, and retained verbose
executed commands, response files, generated graph, compilation database,
objects, archives, scorer, shared libraries and resolved runtime libraries.
The source tree was archived directly from the exact clean pin; the complete
pinned tree has no gitlinks. This compiles the existing comparator, not a new
engine or kernel implementation.

Actual fresh digests:

```text
scorer 019ec12e3be295409e68bce554c455422607529a5c369482b76aadaf7958b930
engine archive 0d63608e91c43c6775e491bae0ea5765fcbfcafa4a1902712dcbd86847010efb
source.tar e7c0f3ac2dd3652f71c11925ca000e65d412083650815659002353840938b4c7
wrapper 52b61b8956aa142fa8a0273394e120c8df390d6fa9fed1346d0661b7be414938
```

The engine archive equals the preserved comparator archive. The scorer has a
new identity and must be bound explicitly in any fresh capture; do not edit an
old manifest or pretend its hash is the historical scorer hash.

The actual configure log identifies GNU16.2.1, NVIDIA CUDA13.4.92, host GNU16.2.1,
rtx5090/sm120a, hwloc2.15.0, liburing2.15, JPEG80, libcurl8.23.0 and the retained
FFmpeg package versions. Source and selected compiler/tool/package inputs were
hashed before use and rechecked; source HEAD and clean tracked status were
unchanged afterward. Successful original receipts and input inventories are
copied locally under
`/tmp/ulw-ninfer-resume-20261102.lvBlne/reference-isolated-v1-evidence`.

The retained `external-input-gaps.txt` remains binding: discovered headers and
explicit command inputs were hashed after compilation, not before; selected
compiler/package hashes do not attest every implicit system/toolkit input or
compiler subprocess. This is a genuine new source/build/link capture, not a
historical archive receipt or a hermetic build claim. No reference scoring or
quality join has run yet. Six fresh BF16/FP8 window captures and exact tokenizer,
corpus, input-ID, device and quality joins remain required on the serial GPU
queue. The build root is retained at3.1GiB until those consumers finish.

The separately reviewed capture script `reference-quality-isolated.sh` is now
staged as `inputs/reference-quality-isolated-v1.sh`, SHA256
`19d8a95f7ce40efa963a6ef903918d72d924ea498a72ac20b32657bcb12ed0e4`.
Parent syntax and ShellCheck pass. It acquires the actual nonwaiting GPU lock
before creating output, verifies the new build receipts and inventories, and
requires one report with49148 scores and the actual four stream IDs for each
KV/window combination. A live busy-GPU admission check exited2 without creating
its proposed output root. No scorer was launched. The script retains actual
native wait statuses and HUP129/INT130/TERM143, fresh build bindings, input
rechecks and service/container snapshots. Tokenizer resource and raw-ID
equivalence remain explicit external joins, not borrowed from the old scorer.
