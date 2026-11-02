# Pinned NInfer quality reference provenance

The historical references are useful leads, but **cannot yet be reused** for
completed 60-key NLL export: the scorer's original source/build/link chain,
authentic process exits, tokenizer and corpus identity, and run-device binding
are not established. If those original records cannot be recovered, fresh
reference scoring with a fully recorded chain is required. No build or scoring
is authorized by this note. An adapter build receipt is not a perplexity-scorer
build receipt.

`E` below means `crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025`.
Parent reports a bounded remote discovery; I did not access the remote host.
I read the four retrieved files under `/tmp` named below.

## Field map

| Field | Available evidence and leads | Missing or unverified |
| --- | --- | --- |
| Source | `E/reference-contract.json` records pin `2c94555b8a74c3feff25df8a50b767c22961e559` and four source hashes. `E/reference-adapter-options-20261026.md` records an earlier partial copied-source audit. | Original full source snapshot/tree digest, actual scorer source and its build-time relationship to the executable are unknown. The documented temporary source copy's checked engine files were unavailable locally. |
| Engine / static library | Contract records remote checkout-relative `build/rtx5090-dev/src/runtime/libninfer_engine.a`, SHA-256 `0d63608e91c43c6775e491bae0ea5765fcbfcafa4a1902712dcbd86847010efb`. | Original archive bytes, build command/configuration, log, exit and proof this exact archive was linked into the scorer remain unverified. The adapter receipt doesn't supply this proof. |
| Scorer | `/tmp/ninfer-reference-inputs.sha256` records `/home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev/apps/ninfer-perplexity`, SHA-256 `18324c39dbc5e7302838c8a2e4fd1c70f0e927c07798f3233c3cba1b75709451`. Parent reports that path exists, size 12,607,816 bytes. | I haven't hashed the actual remote executable or inspected its source, original build/link command, inputs, log or exit. A named binary or current generated build graph doesn't prove the historical build. |
| Build graph | Parent reports `build/rtx5090-dev/build.ninja` (3,161,502 bytes) and `CMakeCache.txt` (44,832 bytes) under the NInfer checkout. | Neither file was retrieved or read here; their current existence doesn't establish the historical graph or successful build. |
| Model | Input receipt records `/data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer`, SHA-256 `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`, matching `E/reference-contract.json`. BF16 report names that path. | Original model bytes weren't inspected locally; the report doesn't itself bind its model to the input receipt by hash. |
| Corpus | Input receipt records `/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927/ppl-slice/manifest.json`, SHA-256 `6cb683e5fd7c2712586a1c1d7d7134ff7341ce627b20c61b1832a8fbc480d260`; BF16 report names it and corpus `ninfer-ppl-1m-v1-slice12k`. `E/quality-corpus-contract.json` records four required LE-u32 stream digests. | Actual manifest and stream bytes were not retrieved; manifest hash isn't proof of each token stream or tokenization. Match actual token IDs and required stream digests before reuse. |
| Tokenizer | `E/raw-token-resource-identity.md` concerns our engine; no NInfer scorer tokenizer digest is present in the retrieved BF16 report. | Actual reference tokenizer bytes/digest and equivalence to the candidate remain unknown; don't substitute our digest or infer it from model path. |
| GPU / driver | `E/reference-contract.json` records RTX 5090 GPU0, UUID `GPU-80ded6bd-1a89-2628-3d94-902187dbab1d`, driver `615.71.09`, 32607 MiB. The BF16 report says device 0. | No original run-specific GPU UUID/driver receipt binding those contract values to the process has been inspected. |
| Input recheck | `/tmp/ninfer-reference-input-recheck.txt` reports `OK` for the scorer, model, corpus manifest and runner. Input receipt gives runner SHA-256 `fe85408d02b1a3bbc0866e7a85fdd7bc20e050dfee6e2291ef90be47d11cbe46`. | These are recorded checks, not independent verification here of original remote bytes or of each process's exact identity. |
| Commands / exits / logs | `E/run-reference-quality.sh` defines six intended BF16/FP8 window invocations. Parent reports six logs and six reports in `/data/parity4-evidence-20261025/pinned-reference-quality`, with no command or exit files. `/tmp/ninfer-reference-bf16-512.log` records completed scoring and the report path; `E/pinned-reference-quality-summary.json` records aggregate exit 0. | Actual captured argv/environment and authentic individual process exit records are missing from the reported root; other five logs/reports were not read here. The single log's completion text and summary exit do not substitute for authentic per-process exit receipts. The script doesn't explicitly produce exit files; an external original transcript might still exist. |

## Retrieved BF16 512/256 report

`/tmp/ninfer-reference-bf16-512-report.json` is 76,731 bytes. It reports
schema 2, causal scoring, BF16 KV, device 0, context 512, stride 256,
prefill chunk 512, score tile 1024, corpus mode `full`, and natural-log
fixed-window truncated-context causal perplexity. Four streams each contain
12,288 input and 12,287 scored tokens, 47 windows each: 49,148 scored tokens
and mean NLL `1.6205715252067148`. The retrieved log agrees on stream count,
target count and completion. The report does not contain an exit-code field or
a top-level logit/hash field. These observations apply only to this one report;
the remaining five require their own inspection and joins.

## Minimal parent-only build inspection

Parent may run the following **read-only queries**, not a build. They were not
run here. They show the current generated target graph and planned commands,
not evidence of historical execution, exit, or binary identity. If a source
file is identified, retrieve the exact source/header and original build receipts
for inspection rather than assuming their identity.

```sh
ninja -C /home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev -t query apps/ninfer-perplexity
ninja -C /home/ndizazzo/dev/oss/ninfer-dev-2c94555b/build/rtx5090-dev -t commands apps/ninfer-perplexity
```

The original `inputs.sha256` and recheck, six raw reports and logs, an authentic
execution/exit transcript, original source/build and link provenance, actual
model/tokenizer/corpus identity, and device binding must be checked against the
exporter contract in `.omo/notes/current-quality-join-contract.md`. If complete
original evidence is recovered and joins match, historical reuse can be
assessed; otherwise these results remain diagnostic and a fresh, properly
recorded producer run is required. Never invent exit codes or relabel files.
