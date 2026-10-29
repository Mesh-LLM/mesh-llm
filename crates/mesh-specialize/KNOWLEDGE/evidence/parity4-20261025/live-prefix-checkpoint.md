# Ordinary request prefix reuse, default off

`MESH_SPECIALIZE_PREFIX_CACHE` accepts explicit JSON limits, for example
`{"max_entries":1,"max_bytes":536870912}`. It enables ordinary stream raw-ID
requests only. Native MTP, sampling, legacy timing, and phase profiling reject
this configuration. An absent selector leaves existing execution unchanged.

The actual request executor now obtains its prefilled session through the
runner. A miss allocates a fresh target, computes the normal prompt chunks,
exports every hidden row, and captures immutable defined state plus complete
hidden. A later exact hit restores an independent owner and returns the saved
terminal selection. It does not run a dummy token. A suffix hit restores the
owner and computes the remaining prompt before capturing the extended prefix.

Suffix reuse requires a cached frontier on the cold chunk boundary. Otherwise
the runner computes the full prompt again, because changing prompt chunk
arithmetic can change model results. Identity binds the verified artifact,
actual PTX and pre-execution arithmetic report, KV format, and capacity. The
cache belongs to one runner and never crosses a process/profile boundary.
Reported `hits` count actual independent restorations; `lookup_matches` also
includes a longest-prefix match rejected for misaligned cold chunking. The latter
does not imply any prompt rows were reused.

The intended warmup uses a disposable cold session and does not populate this
cache. Hardware caught that initial configuration happened before raw warmup,
which produced three hits instead of the required two across three repetitions.
All cold/cached output IDs and cursors still matched, but that policy gate failed.
Configuration now happens after the completed warmup; a fresh native proof is
queued. Raw repetition one must record insertion; later repetitions may hit.
Request wall time includes lookup, restoration/allocation, computation, and
capture. It does not silently exclude cache work. Existing raw timing still
includes allocation. The cache-specific prefill attribution includes restoration,
allocation, and capture as part of obtaining the target owner. With caching off,
prefill attribution continues to exclude session allocation as before.

The standalone hardware checkpoint proof passed BF16/FP8 with eager/graph
settings: exact restore, two different suffixes after eviction, full state,
hidden/logit comparison, and three cache hits per partition. This is not yet a
live cached-request qualification. The new live integration has no hardware
receipt yet. Draft rebuild, stochastic MTP, paging, and full latency parity remain
separate unfinished work.
