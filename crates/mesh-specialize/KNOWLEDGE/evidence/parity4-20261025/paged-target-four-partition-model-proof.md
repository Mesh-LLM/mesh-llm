# Actual paged target identity and backing

All four BF16/FP8 eager/graph-auto model partitions passed dense-versus-paged
comparison. Each arm completed two 106-input/32-output requests at capacity 40,960.
Every generated ID matched the dense control, and final cursors were 137. The
completed command exited zero; parent read every repetition and bound all eight
raw report hashes plus executable, PTX, and launch script.

BF16 target state mapped 228,589,568 bytes from a logical 2,838,298,624-byte
arena, or 8.05%. FP8 mapped 257,949,696 bytes from a logical 1,527,578,624-byte
arena, or 16.89%. These are actual VMM backing observations, not an allocator
estimate or process/device high-water measurement. Eager and graph-auto reports
agree on the mapped extents for each KV format.

`paged-target-four-partition-model-proof.json` retains exact bytes, IDs/cursor
checks, and immutable launch bindings. Sparse forks, prefix eviction/restore,
explicit graph ownership/lifetime, affected-stack sanitizers, and matched latency
remain separate. Paged state remains opt-in and dense remains the default.
