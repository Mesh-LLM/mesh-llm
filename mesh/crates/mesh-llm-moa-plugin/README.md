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

Enable the `mesh-moa` plugin (`[[plugin]] name = "mesh-moa"` in
`~/.mesh-llm/config.toml`) and set
`MESH_MOA_CAPTURE_PATH=/path/to/moa-turns.jsonl` on the node running the
committee to append one JSON line per reducer-synthesized answer turn with
keys `ts`, `messages`, `drafts` (`model`, `role`, `confidence`, `text`),
`final`, `synthesized`, `refined`, `reducer_used`, `turn_kind`, `elapsed_ms`,
and `workers` (`model`, `role`, `succeeded`, `elapsed_ms`).

Drafts can come from any worker size tier in the committee; `refined` marks
turns where the cross-peer refinement round ran and replaced round-1 drafts
with round-2 rewrites. Single-survivor passthroughs, tool turns, reducer
failure fallbacks, uncertainty fallbacks, and error responses are skipped
([#2575](https://github.com/Mesh-LLM/mesh-llm/issues/2575)). A record can
still hold one draft when only one worker answered and the reducer rewrote it
(for example, a truncated draft); filter on `drafts` length when you need
multi-draft pairs. The capture path must live inside a private directory owned by the service
account (`0700` on Unix; an owner-only folder ACL on Windows, since newly
created Windows files inherit their DACL from the parent directory). On Unix
the file is opened with `O_NOFOLLOW | O_NONBLOCK`, created with `0600`
permissions, and checked on the opened handle before each append: non-regular
files (such as FIFOs or devices) and existing or rotated files that grant any
group or world access (`mode & 0o077 != 0`) are refused. Appends hold an
exclusive OS file lock across length checks, writes, and partial-write
rollbacks. Completed reducer outputs only (`finish_reason == "stop"` with
non-blank text after thinking removal) are recorded; blank or token-limit
cut-off replies (`finish_reason == "length"`) are skipped. Nothing is gossiped.
The file grows without limit; rotate it by renaming it (no restart needed,
since each append reopens the path). Redaction belongs to whatever consumes it.
Unset or empty (default) writes nothing.
