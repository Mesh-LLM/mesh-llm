# mesh-llm-moa-plugin

Built-in virtual-model plugin that exposes MeshLLM's Mixture-of-Agents engine
through the generic plugin protocol. The plugin owns MoA orchestration while
the host retains model discovery, placement, nested inference, accounting, and
OpenAI-compatible response framing.

It is off by default. Enable it with a `[[plugin]]` entry named `mesh-moa` in
`~/.mesh-llm/config.toml`; it then answers non-streaming text chat sent to
`model: "mesh"`. Everything else uses core single-model routing.

The built-in MoA policy strips thinking text from direct and aggregated public
answers. The current path does not preserve a separate copy of that text for
later use; a future arbitration policy that needs it requires an explicit
change to the worker response handling.

## Opt-in turn capture (research)

Enable the `mesh-moa` plugin (a `[[plugin]]` entry with `name = "mesh-moa"` in
`~/.mesh-llm/config.toml`) and set
`MESH_MOA_CAPTURE_PATH=/path/to/moa-turns.jsonl` on the node running the
committee to append one JSON line per reducer-synthesized answer turn with
keys `ts`, `messages`, `drafts` (`model`, `role`, `confidence`, `truncated`, `text`),
`final`, `synthesized`, `refined`, `reducer_used`, `turn_kind`, `elapsed_ms`,
and `workers` (`model`, `role`, `succeeded`, `elapsed_ms`).

Drafts can come from any worker size tier in the committee; `refined` marks
turns where the cross-peer refinement round ran and replaced round-1 drafts
with round-2 rewrites. Single-survivor passthroughs, tool turns, reducer
failure fallbacks, uncertainty fallbacks, and error responses are skipped
([#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575)). A record can
still hold one draft when only one worker answered and the reducer rewrote it
(for example, a truncated draft); filter on `drafts` length when you need
multi-draft pairs, and on `truncated` to drop drafts the worker's token limit
cut off. The capture path must live inside a private directory owned by the service
account (`0700` on Unix; an owner-only folder ACL on Windows, since newly
created Windows files inherit their DACL from the parent directory). On Unix
the file is opened with `O_NOFOLLOW | O_NONBLOCK`, created with `0600`
permissions, and checked on the opened handle before each append: non-regular
files (such as FIFOs or devices) and existing or rotated files that grant any
group or world access (`mode & 0o077 != 0`) or belong to another user are
refused. A file created with `touch` under the default `022` umask is `0644`,
so it is skipped with a warning on every turn; let the plugin create it or
`chmod 600` it. Appends hold an
exclusive OS file lock across length checks, writes, and partial-write
rollbacks. Completed reducer outputs only (`finish_reason == "stop"` with
non-blank text after thinking removal) are recorded; blank or token-limit
cut-off replies (`finish_reason == "length"`) are skipped. Nothing is gossiped.
The file grows without limit, and faster than the traffic suggests: every
record repeats the full `messages` history, so one conversation's footprint
grows with the square of its length (25 turns of about 2 KB each write about
1.3 MB for about 50 KB of distinct text). Rotate it by renaming it (no restart
needed, since each append reopens the path); an append that opened the file
just before the rename finishes in the renamed file, so wait a few seconds
before archiving or deleting it. The plugin logs one warning with
the path when capture turns on. Redaction belongs to whatever consumes it.
Capture is best effort: a turn is skipped with a warning when 32 writes are
already pending, when another process keeps the file locked for 2 seconds, or
when an append fails, so the file can have gaps. Unset or empty (default)
writes nothing.
