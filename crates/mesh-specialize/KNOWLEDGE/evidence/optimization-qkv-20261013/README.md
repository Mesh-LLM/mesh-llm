# Bounded QKV lifetime evidence, 2026-10-13

The corrected prefill-triple arena plan matched 256 generated tokens in each of
18 off/on pairs at actual capacity 40960. An untimed 512-token prefill profile
recorded 16 `fp8_a8_prefill_tma_mxf8_triple` launches when enabled and none in the
control. Graph/eager memcheck and synccheck exited 0 with zero reported errors.
The run remains **INCOMPLETE**. Racecheck has no exit receipt, and no timing pairs
ran. No quality, transient-peak, request-latency, or speedup claim follows.

`run.tar.gz` preserves the frozen native build, the original CLI-usage failure,
the interrupted corrected run, the separate recovery receipt, and their scripts.
Its SHA-256 is
`3a000598a9c643fa8c4ddd68ff9e7e70f9d0f6f7ebf2eafe5433bb5499c786a8`.
`source-overlay.tar.gz` contains the 15 parent-owned source files frozen over
HEAD `20315d79ba8bc74f1f7d35049638247335ff9e03`. Its SHA-256 is
`6b6b6fe7389faa13a96c587e1626e75a9eda7c174050e9f138e1f660df259ce4`.
Neither archive contains the unfinished teacher or new private kernel overlays.

Verify both sidecars from this directory with `shasum -a 256 -c *.sha256`.
Extract the run into a new directory, never over the retained originals. Replay
the bounded check with:

```sh
bash check-receipts.sh /absolute/extracted-root /absolute/new-result.json
```

The expected exit is **3**, with `qualification="INCOMPLETE"`. Exit 1 means an
asserted receipt no longer verifies; exit 2 means an invalid invocation. Recorded
absolute executable, model, and output paths refer to the original Carrack run.
The checker reconciles archived recorded identities, arguments, input prefixes,
reports, sanitizer logs, and recovery. It does not require those remote paths to
exist or authenticate a newly supplied model or executable.

```sh
bash test-check-receipts.sh /absolute/extracted-root
```

The regression script checks the immutable archive and twelve invalid mutations
in private temporary copies. See [`QA.md`](QA.md) for exact scope and failures.

## Superseded by optimization-qkv-20261014

The follow-up qualification is recorded in
[`../optimization-qkv-20261014/README.md`](../optimization-qkv-20261014/README.md).
