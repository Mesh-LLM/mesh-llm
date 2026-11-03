# Authentic pinned reference observations

Status: bounded reference tokenization, six quality windows and external HTTP
lifecycle observations completed on Carrack. These do not establish candidate
quality, performance parity or all 15 C3 mechanisms. Failed attempts and original
statuses remain retained separately.

## Tokenization and quality

The isolated scorer at pin `2c94555b8a74c3feff25df8a50b767c22961e559`, executable
SHA-256 `019ec12e3be295409e68bce554c455422607529a5c369482b76aadaf7958b930`,
produced four observed 12,288-token vectors through the reviewed ABI observer.
Raw little-endian u32 and JSON vectors matched the frozen corpus contract and
text bytes. Observation `73f53236e6908fb1f4c3c8c226aef1b233f1c2bf25ec0f58727999b6145b0202`
records four entered/completed calls, null error and deliberate inferior
termination before scoring. Debugger exit 0 is not a scorer completion receipt.

Six subsequent fresh scorer processes completed with original exits 0. Each
report contains four streams and 49,148 scored tokens:

| KV | Context / stride | Mean NLL |
| --- | --- | ---: |
| BF16 | 512 / 256 | 1.6205715252067148 |
| BF16 | 4096 / 2048 | 1.4632580313730301 |
| BF16 | 8192 / 4096 | 1.4446754970944995 |
| FP8 E4M3 R256 | 512 / 256 | 1.6208592067653507 |
| FP8 E4M3 R256 | 4096 / 2048 | 1.4639748050100432 |
| FP8 E4M3 R256 | 8192 / 4096 | 1.4469157674096853 |

Roots `reference-isolated-token-polaris-20261102-v1` and
`reference-isolated-quality-polaris-20261102-v1` are under the Carrack parity
worktree's `evidence/`. The quality manifest is
`826380dcbc6b0309005f2ad18045507899a7ce7f88a6b0b1c5a558bcff5db655`.
Original wrapper/postcheck statuses, manifest hashes, service preservation and
GPU release were verified. Candidate NLL-threshold and resource joins remain
separate gates; fresh reference scores alone cannot pass them.

The existing Rust CPU-only artifact inspector subsequently hashed all 1,246
physical objects and verified the pinned model before and after inspection.
Directory-selected text resource bytes have these SHA-256 identities:

| Resource | SHA-256 |
| --- | --- |
| tokenizer.json | `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3` |
| tokenizer_config.json | `b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27` |
| chat_template.jinja | `a497db9e663941e6f7a05307c2bafa8374c12e142ad1fbea6229888d41f1ab16` |
| generation_config.json | `e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e` |

Inspection root `fresh-quality-resource-inspection-polaris-20261103-v1` retains
report `234ff54216828ec02dd4c2f8b1e2d0667660e0c5a54e109937c64c5e971cabb7`
and manifest `e4c6d47bf10b13caf56b40ed62bd0a8e6be85f9639b4a655147873922e7fb257`.
Original exits, manifests and cleanup passed. Both retained consumer sources
select these embedded text resources. Resource byte identity plus the four
observed corpus vectors supplies separate resource/fixed-input joins; it does
not establish all-text tokenizer semantics or a speculative proposal domain.

## External request cancellation

The existing pinned `ninfer-serve` and Rust `specialize lifecycle-observation`
producer completed a native HTTP cohort. The observer subscribed to server
JSONL before requests, observed computed first-request progress (2,048 of
12,299 prepared tokens, cache 0), admitted a second request (22 prepared tokens),
then closed the first socket. Distinct correlated schema-31 records contain
exactly one `request_done` cancellation and a second `stop_token` completion.

The first attempt used comma-separated raw IDs as text and correctly failed
HTTP 400 because the prepared prompt exceeded 40,960 tokens. The successful
fresh attempt used authenticated Wikitext text already observed as 12,288 raw
tokens, without changing server limits. Both roots are retained.

The controller used actual Linux pidfds and executable/argv/parent checks before
signaling its owned server with SIGTERM. Observer and server both exited 0;
the parent verified original collector/postcheck/final exits, full input/evidence
manifests, owned-child absence, cache cleanup and equal service snapshots with
Comfy off. Successful root: `reference-lifecycle-native-polaris-20261102-v2`.

```text
server 6b1693290084bc82c261655f4c4d835607e30470e6c15a4fb2d152abaa06aea2
Rust observer 7ad662cbb0ca391621fdecd76b81bce3c7795968233c62508d1c48075075a109
native report 40105858350d6be8b456d48c9076b8287c20cf961d146d9dd231efea753198ea
evidence manifest b9f07bd177a70ac025c2f253ae6e1a8f53f8d2e5fae31039b2e21849106b9d14
```

This is client-observed ordering, not proof of GPU overlap. The report keeps
`result:incomplete`, `native_qualification:false`, and false internal retirement,
engine drain and fairness claims. Automatic context capacity is not a proof that
two arbitrary full contexts fit. Raw-ID benchmark semantics and C2/C3 parity
remain unqualified by this HTTP observation.
