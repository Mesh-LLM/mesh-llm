# Chunked long-window model scoring

Item 23 removes the scorer's former 512-row session ceiling while keeping each
scorer invocation within its resident guard. `MAX_CONTEXT` is now 40,960;
scorer batches contain at most 2,048 rows. `MESH_SPECIALIZE_SCORE_FORWARD_ROWS`
defaults to 512, accepts 1..=2048, and rejects invalid values.

Attempt A failed because a whole concatenated hidden-state buffer was passed to
`Scorer`; `resident_score.rs:160-162` requires 1..=2048 rows. Its complete
filtered receipts are retained under `attempt-a-failed/` as a failed attempt.
The passing run is under `attempt-b/`.

Carrack attempt B verified 49,148 target tokens. The 512/256 old-T bundle
(xtask `acab92e5…`) and new bundle (xtask `16dc5aad…`, PTX `f1b02ffb…`
unchanged) are bit-identical with mean NLL 1.621171319503428. At 4,096/2,048,
mean NLL is 1.463740811761507 (PPL 4.3221); at 8,192/4,096 it is
1.446735614836424 (PPL 4.2492). Chunk sizes 512 and 2,048 were observed
bit-identical at both long-window settings.

These results verify the scorer-capacity change and chunk invariance. They do
not close item 23's per-candidate quality gates; those still require individual
runs.
