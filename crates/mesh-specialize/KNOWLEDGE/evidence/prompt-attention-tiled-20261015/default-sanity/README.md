# Tiled prompt-attention default sanity

- Default change is in commit `9843f3c79` (`feat(specialize): default to tiled prompt attention`).
- Carrack run result: PASS; exit code 0.
- With the flag unset, attention selects `attention_prompt_bf16_tiled`; with the flag OFF, it selects `attention_prompt_bf16_pipelined` in all three cases.
- DEFAULT and OFF generated identities are identical at pg19-512 MTP0, wiki-32k MTP0, and pg19-8k MTP4 (BF16, capacity 40960, 256 tokens).
- The `bogus` flag value is rejected with exit code 1.
- `prompt_attention` tests: 14 passed.
- Related commits: xtask `6b32e6f…`, PTX `914ae080…`, model `74d2c571…`.
- Failed build attempt retained: all-targets/all-features check failed on unresolved `crate::kernels` imports in `mesh-specialize-validate`; unrelated and pre-existing.
- Failed sanity attempt retained: the one-output-token rejection probe hit benchmark bounds.
- Receipts copied from Carrack `/home/ndizazzo/dev/mesh/worktrees/tiled-default-20261016.ktW548`.
- Raw receipt files larger than 500 KB are omitted and listed with SHA-256 and byte size in `raw-manifest.txt`.
