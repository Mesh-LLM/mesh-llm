# Native-request observations, 2026-10-17

Additive diagnostic evidence only. Independent review bg_a4987ca1 approved this scope.
No published performance claim, CI pass, or cross-engine qualification is made.
Review found no blockers. See review.md for the bounded approval record.

Live originals remain on Carrack under
`/home/ndizazzo/dev/mesh/worktrees/native-request-20261017.trou4P/native-qa-a`.
Archive originals remain at `/tmp/native-request-archive-20261017.cE4eTm`.
The existing local archive mirror is
`/tmp/native-request-archive-20261017.0m5K0X/native-request-archive-20261017.cE4eTm`.

`live/result.json` summarizes 12 measured calls, four identity calls, and
eight diagnostic samples. There are two AB/BA pairs per mode, not seven.
`live/offline-final-v2/observations.json` retains ten native observations.
Both live task exits remain rc=1. Console errors and failed identity assertion
are retained. `offline-final/` is the failed initial finalizer, separately
from corrected `offline-final-v2/`, whose successful exit is offline only.
The initial finalizer asserted a warmup log string absent from INFO logs.
Its exact traceback was not present in the collected original directory.

Native plain timing runs from session allocator through release and context
drain. MTP aliases the outer decode call with allocation and cleanup.
NInfer uses total minus prepare. These have different cleanup/readiness rules.
NInfer internal hi4 warmup is source-backed, not observed in INFO logs.
Listening and full-prompt warmup are observed; source/binary correspondence,
trial/server association, and token-ID identity assumptions remain retained.
Archive association is supplied/corroborated, not proved by these receipts.
`build/RESULTS.md` records Linux 2 report, 7 clock, 10 accounting, and 137
xtask passes, plus baseline Clippy and validation failures. Build rc=101 stays.
`build/SEAL-NOTE.md` explains the initial seal issue; final-receipts.sha256
is the later seal. Live seal has 1,241 entries; archive seal has 932 entries
plus itself, with 3,391 primary before/after inputs. Archive admits 245 NInfer
observations and rejects 52 older reports missing the new native field.

`originals.json.gz` lists absolute original paths, SHA-256, bytes, disposition,
and hash basis for every collected/omitted original in the declared scope.
Large raw dumps, binaries, and model bytes stay at their original paths.
Gzip receipts decompress byte-for-byte. No original analyzer was rerun.
Run `python3.14 -B verify.py` here. `manifest.json` covers every other file.
