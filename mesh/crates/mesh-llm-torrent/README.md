# mesh-llm-torrent

Vendor-neutral BitTorrent model acquisition engine and pluggable torrent index
resolvers for MeshLLM.

## Ownership

- Owns the `TorrentIndex` resolution trait and built-in index adapters (direct
  `magnet:` / `bt://` / `.torrent` references, generic JSON HTTP indexes, and
  optional third-party site adapters such as Pirate Face).
- Owns selective-file BitTorrent downloading (via pure-Rust `librqbit`),
  SHA-256 content verification, and atomic staging into MeshLLM's canonical
  Hugging Face Hub or BitTorrent-native cache layouts.
- Does **not** own CLI parsing, config file storage, mesh gossip transport, or
  inference runtime loading.

## Consumers

- [`mesh-llm-host-runtime`](../mesh-llm-host-runtime/README.md) uses this crate
  as an optional model download backend alongside Hugging Face.
- Skippy does not depend on this crate.
