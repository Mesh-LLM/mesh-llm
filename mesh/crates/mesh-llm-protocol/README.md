# mesh-llm-protocol

Wire protocol ownership for Mesh LLM control-plane traffic.

Signed node records optionally carry bounded, namespaced opaque peer evidence at protobuf field 27. The existing origin signature covers the evidence and supply claims together. Relays retain the original signed bytes, including unknown fields.

This crate owns the dependency-light protocol surface that is shared by the
host runtime and embedded clients:

- the source node protobuf schema under `proto/node.proto`
- generated protobuf message types under `proto::node`
- QUIC ALPN values and mesh stream type constants
- control-frame validation and encode/decode helpers
- memory limits for decoding gossip frames and signed records on hosts and clients
- legacy JSON v0 compatibility helpers
- canonical config hashing

The host enables `host-control` to decode tunnel, owner and stage messages.
Outbound clients can check gossip without linking the Skippy stage protocol.

Host-specific conversion between protocol messages and runtime-owned structs
still lives in the host crate until the control-plane and runtime boundaries are
separated. Keep runtime orchestration, CLI output, routing policy, and process
lifecycle code out of this crate.
