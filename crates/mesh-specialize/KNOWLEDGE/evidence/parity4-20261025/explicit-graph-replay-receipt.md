# Explicit graph replay receipt

The raw call-return benchmark executed the explicit graph runner but discarded
its report before serializing each request. The completed dense/paged output
identity batch therefore proves output/storage behavior, not a retained replay
counter. Reported execution selection alone is insufficient application evidence.

The raw completion object now retains one scalar from the actual `GraphDecode`
owner before it is dropped. The scalar increments only after successful replay,
selection readback, and cursor commit. Serialization exposes
`successful_graph_replays` per request; eager execution reports null. No JSON
assembly or memory query is added to the decode loop. This additive diagnostic
does not change kernel selection or execution semantics.

The two explicit graph arms must be rerun after compiler/build gates with the
new immutable tool, require 63 successful replays for 64 outputs, and compare
all IDs with the retained dense stream control. Original passing reports remain
unchanged. Replay receipts do not qualify complete owner-retirement safety,
matched performance, or final context technique parity.
