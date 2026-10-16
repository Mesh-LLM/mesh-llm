Source: /home/ndizazzo/dev/mesh/worktrees/decode-v2-default-20261016.ABc3NF
Tested commit 41d4e0485; archived HEAD b3a3668c4.
Default BF16 selects v2; explicit v1 selects v1.
FP8 KV unset selects v1 (rc 0); FP8 KV with explicit v2 exits rc 1: “requires BF16 KV”.
Bogus version exits rc 1: “must be v1 or v2 (found \"bogus\")”.
Default vs explicit v2 identities match exactly at pg19-512 (MTP off), wiki-32k 32767 tokens (MTP off), and pg19-512 mtp4.
Cap: 40960 tokens; output: 256 tokens.
decode_attention_plan tests: 17 passed.
Hashes: xtask 29769e4d…, PTX 914ae080…, model 74d2c571….
Services restored; ninfer-qwen38 active; :1235 health 200.
