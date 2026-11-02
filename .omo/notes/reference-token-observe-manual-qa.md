# Token observer manualQa

Implementation and local checks only. Live token observation is not verified. This child is prohibited from SSH/GPU execution; the current host is arm64 Darwin, not the target x86_64 Linux GDB host. No scoring verdict is produced.

## surfaceEvidence

| scenario id | criterion reference | surface | exact invocation | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| syntax-fixtures | observer syntax and bounded LE vector parsing | Local Python CLI | `python3 .omo/notes/reference-token-observe-check.py` | PASS, exit 0; syntax and fixtures only | local-check, check-source |
| diagnostics | edited observer diagnostics | Language server | `lsp_diagnostics(filePath=".omo/notes/reference-token-observe.py", severity="error")` | PASS, no diagnostics found | local-check |
| live-four-streams | four real returns, text-byte identity, candidate token equality, own-inferior termination | Target x86_64 Linux GDB launched by parent under GPU lock | `TOKEN_OBSERVE_PARENT_GPU_LOCK_HELD=1 TOKEN_OBSERVE_ABI_REVIEWED=rdi-sret_rdx-len_rcx-ptr_x86_64 RUNNER_E="$E" TOKEN_OBSERVE_CANDIDATE="$CANDIDATE" TOKEN_OBSERVE_ABI="$ABI" TOKEN_OBSERVE_SOURCE_LIST="$SOURCE_LIST" bash reference-token-observe.sh "$RT" "$NEW_OUT"` | FAILURE / BLOCKED here: target-host access and parent-held GPU lock required; exact concrete paths must be supplied by parent | observer, launcher |

## adversarialCases

| scenario id | criterion reference | adversarial class | expected behavior | verdict | artifactRefs |
| --- | --- | --- | --- | --- | --- |
| vector-bounds | bounded vector parsing | reversed, unaligned, null, oversized size/capacity | Reject before token payload read | PASS in five deterministic local fixtures | local-check, check-source |
| ABI-text | entry ABI/text identity | wrong register layout, unexpected text length, changed text bytes | Reject before unbounded memory reads; terminate owned inferior | FAILURE / BLOCKED for live GDB: target runtime required | observer |
| termination | stop before score request | unwound frame, fewer/excess/nested calls, token mismatch | Nonzero observer status; never continue after fourth return | FAILURE / BLOCKED for live GDB: parent GPU run required | observer |
| UI | token observer CLI-only scope | browser/desktop interaction | not_applicable: no browser or desktop surface is changed | not_applicable | launcher |

## artifactRefs

| id | kind | description | path |
| --- | --- | --- | --- |
| observer | source | GDB Python observer; reads actual input and returned vector only | `.omo/notes/reference-token-observe.py` |
| launcher | source | Parent-only launcher, sanitized environment, owned HOME, input hashes and service snapshots | `.omo/notes/reference-token-observe.sh` |
| patch | patch | Complete apply_patch artifact for both remote script paths; equivalent implementation with condensed comments/assignments | `.omo/notes/reference-token-observe.apply_patch` |
| local-check | transcript | Recorded invocation, exit 0, syntax/fixtures and diagnostics | `.omo/notes/reference-token-observe-check.log` |
| check-source | source | Deterministic local fixture runner; never imports GDB or launches GPU work | `.omo/notes/reference-token-observe-check.py` |

## Remaining prerequisites

Parent supplies the reviewed disassembly receipt, candidate JSON with `corpus_id` and exactly four `streams` records containing `id`, `domain`, `tokens`, `sha256_le_u32`, and newline-delimited actual main/corpus/engine source paths. The source list is hashed, not a historical build provenance claim. Parent holds `/tmp/mesh-specialize-gpu0.lock` externally and exports the lock marker. Exact target GDB architecture name `i386:x86-64`, low-half userspace addresses, the reviewed LE vector layout, and GDB FinishBreakpoint behavior still require the real run. GDB Python 3.14.8 availability and register ABI were reported by the parent, not independently executed here. All observation statuses concern the observer, never successful scoring.
