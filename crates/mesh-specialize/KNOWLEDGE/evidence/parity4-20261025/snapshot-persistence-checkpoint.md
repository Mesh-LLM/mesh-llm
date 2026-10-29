# Exact duplicate snapshot persistence

Boundary evidence writes immutable content-addressed chunks. Previously every
duplicate still created, wrote, and fsynced a temporary file before discovering
the existing destination. Full Run/Skip and retained-state comparisons repeat
many identical chunks, so those writes supplied no additional evidence.

Persistence now checks an existing destination first, verifies readonly extent
and every byte, and reuses it without another write/fsync. A concurrent creator
still goes through no-clobber persistence and the same exact comparison. A digest
alone never proves equality. Existing files are not rewritten or trusted merely
because their filename matches.

The owning tests cover exact repeated snapshots, multi-chunk differences,
tampered manifests, and a new same-extent readonly data corruption witness.
This changes evidence I/O only, not inference, snapshot contents, or acceptance
bounds. No measured end-to-end qualification speedup is claimed yet.
