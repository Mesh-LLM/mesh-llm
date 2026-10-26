# Genuine short-answer EOS discovery

The six nearby BF16 prefixes at 2048, 2050, 2046, 2052, 2054 and 2044 all
retained only `[248046]`, stopped immediately and discarded zero outputs.
Their state/arithmetic checks passed, but none met the unchanged midround gate.
`canonical-bf16-eos-discovery-negative.json` retains every actual report hash.
The two original BF16 midround qualification rows remain unmet.

The new discovery changes the prompt rather than retrying more nearby lengths.
Four actual native-tokenizer chat prompts request a one-word or one-digit answer.
They use the exported tokenizer whose SHA-256 matches the benchmark's embedded
resource, `0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3`,
and its native template, SHA-256
`a497db9e663941e6f7a05307c2bafa8374c12e142ad1fbea6229888d41f1ab16`.
Preparation with tokenizers 0.22.2 and Jinja2 3.1.6 produced 22, 24, 27 and 23
input IDs. No output was retokenized and no expected generated token was invented.

`short-eos-fixtures.json` retains rendered text, actual IDs, input-file and
little-endian ID hashes. To reproduce preparation, place those exact resources
beside `prepare-short-eos-fixtures.py` as `eos-tokenizer.json` and
`eos-chat-template.jinja`, then run the script in an environment with the pinned
libraries. It refuses an existing `short-eos-fixtures` output directory.
The source hashes are inputs, not authorization to fetch a different tokenizer.

`run-short-eos-discovery.sh` runs both BF16 eager and graph-auto for each prompt,
under one GPU lock, retaining all attempted receipts. It still requires exact
ordinary/speculative IDs, a real stop, more than one but fewer than sixteen
retained outputs, and a positive unpublished suffix count under both head
policies. EOS IDs remain `[248044,248046]`. Only a fixture passing both graph
partitions is selected. This is queued discovery, not a passing scenario or a
change to the qualification inventory.

The generator executed successfully against the actual resource hashes; its
archived source passed explicit Python compilation. The runner passed shell
syntax and ShellCheck. Hardware results are pending. No new test module was
added for this one-off fixture preparation; actual prepared hashes and the
existing scenario gates are the evidence being exercised.
