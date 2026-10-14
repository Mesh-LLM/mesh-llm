# 32K prompt-attention gap: BF16 KV, FP16 V

## Result

| Side | Attention kernel | Warm launches | Median duration per launch | Ours / NInfer |
| --- | --- | ---: | ---: | ---: |
| Ours | `attention_prompt_bf16_pipelined` | 768 | 6058.093 us | 1.38511x |
| NInfer d44ab584 | `bf16_kv_tiled_mma_kernel` | 768 | 4373.720 us | 1.38511x |

The measured gap is 38.51%, well above the 5% threshold. This is prompt-attention
kernel time, not end-to-end request latency. The median spans increasing context
lengths across 2048-row chunks.

## Method

On Carrack, three fresh full-model processes per side ran on GPU 0, alternating
side order. Each used the same 32767-token wiki prompt, BF16 KV, capacity 40960,
2048-row chunks, and speculation off. Ours excluded its built-in full-prompt
warmup. NInfer received the same prompt twice, and only prompt attention from
the second request was counted. CUDA GPU activity durations came from Nsight
Systems. Each side produced 768 warm attention launches across the three
processes. The measured NInfer source and binary identity are recorded in
`attempt-a/ninfer-v-source.json`; run details and per-process logs are retained
under `attempt-a/`.

The first attempt is preserved in `attempt-1-failed/`. Its kernel-name filter
missed NInfer's attention kernel, so that attempt is not used for the result.

## Conversion share: not measured

The BF16 V conversion share is **NOT MEASURED**. Nsight Compute could not access
GPU 0 performance counters (`ERR_NVGPUCTRPERM`, exit code 1). The command and
permission error are retained in `attempt-a/ours-late-ncu.argv.json` and
`attempt-a/ours-late-ncu.log`. No conversion-time attribution can be inferred
from the timing comparison.

## NInfer V representation

With `--kv-dtype bf16`, NInfer still stores V as FP16. Its append kernel converts
BF16 V and stores the FP16 value at
`src/ops/kv_cache/append/kernel.cuh:96,102`. The BF16 causal-cache attention
kernel takes `const __half* cache_v` and uses FP16 shared V at
`src/ops/softmax_attention/dense/causal_cache/bf16/tiled_mma.cuh:16,35`.
The checked source excerpts are in `attempt-a/ninfer-v-source.json`.

## Next step

Run a bounded operator experiment comparing BF16 V with FP16 V in the prompt
kernel. Keep BF16 K fixed and isolate V representation. Treat FP16 V as an
experiment, not a default change, until correctness and the conversion's cost
are measured.

## Excluded receipt files

Raw Nsight Systems `.nsys-rep` reports, SQLite exports, prompt text, and
request/input dumps are not copied into this directory. Each row gives SHA-256,
byte size, and receipt-relative filename. PGID files were also excluded; none
were present. These excluded captures exceed the evidence directory's 10 MB
budget on their own.

| SHA-256 | Bytes | Excluded file |
| --- | ---: | --- |
| `c7013a95baec7fe8873a171cd1f3d3ee6302d7b777ad93b7494905850e796e8e` | 3254860 | `attempt-a/ninfer-rep1.nsys-rep` |
| `e128984d5b14337a7032f6b3b1ef894d55398d43c942909f3f2b489cf8bf0a20` | 3251868 | `attempt-a/ninfer-rep2.nsys-rep` |
| `05079f9147d44964dbf09530abc7a7eae5490ce5d62747b659cdbbdf62b0ac2f` | 3254001 | `attempt-a/ninfer-rep3.nsys-rep` |
| `778658fc14772a7e3b1f75ce288bbc66cb67f0120ac846bf8c5e583ab52a5f13` | 11912206 | `attempt-a/ours-rep1.nsys-rep` |
| `4a06d029b1910d2d9a3738a6f1aa8e0c08088f26059e8cf88c57f81101951127` | 11900427 | `attempt-a/ours-rep2.nsys-rep` |
| `839230a3bbe8491630d53ae9d233d436ad7211bb682f307cd0ed0786ec31cb98` | 11899098 | `attempt-a/ours-rep3.nsys-rep` |
| `9827d602366a141fa0df4164dfe1892ca7563277cf6f0b9efd43e3f6722fd080` | 8282112 | `attempt-a/ninfer-rep1.sqlite` |
| `78fa6c894470d063cf7a65acb0b68455e50fc2740a4bbfd198b45ab6a945373e` | 8294400 | `attempt-a/ninfer-rep2.sqlite` |
| `d7ced8f553c5cb5dfccf06d6ad01a3612f344e89c90b529fa84513881fb0f631` | 8282112 | `attempt-a/ninfer-rep3.sqlite` |
| `19cb3b96eb492acee969990569e1f2058e6f85678b7fc0b240f24367df5e9ef7` | 33984512 | `attempt-a/ours-rep1.sqlite` |
| `6e4917826eb8d30de8a1faf8dceb1c445928e0872063141823253772c6937db0` | 33968128 | `attempt-a/ours-rep2.sqlite` |
| `d10e1966709ae413e19bd63542692d50f2ebb0fdab748beb11c48eb40011face` | 33972224 | `attempt-a/ours-rep3.sqlite` |
| `8d9bda83ea61528218483f3aa616c25df327fc8ac2debf2d95186ba61d58ed85` | 3246075 | `attempt-1-failed/ours-rep1.nsys-rep` |
| `75a5dc3c2bee00f748b8f7288d9a01f842313db093820343d21b031b333608c3` | 11912320 | `attempt-1-failed/ninfer-rep1.nsys-rep` |
| `44b1133041003e6f9c35fd7c568566f9b8de63212a2b5627aecdb3aa70a37882` | 8257536 | `attempt-1-failed/ninfer-rep1.sqlite` |
| `4da85b81c61bc9cdc9a56fc232d6ab6046f84d34fe431770475eb0f9942ccddd` | 33959936 | `attempt-1-failed/ours-rep1.sqlite` |
| `f904cd9f6b5a1bf4cd386766b20d0230472968a713ace2f8242ef8341405b163` | 386 | `attempt-a/input.json` |
| `a92639df03caee217864389154f2eb8493562d709a29d352689e2c1d57d78403` | 900 | `attempt-a/ninfer-rep1-request1.json` |
| `f7ccfeab58cefeff47f6bdbefe20567b6a8d6eb62001134d6f4a75db0def809b` | 901 | `attempt-a/ninfer-rep1-request2.json` |
| `21a4e42ba2513b7362a22a10bf96747224bedb19f823f795886f75c456360c06` | 16930 | `attempt-a/ninfer-rep1-requests.jsonl` |
| `8d6bcb0c0cf33bcc2cc8bfc611db8b64f4ef8ff955d044834e074aff67e37c9a` | 892 | `attempt-a/ninfer-rep2-request1.json` |
| `d54e66bc7831337b416f9220f37279176b0d5881f46964c46158010296de08bd` | 894 | `attempt-a/ninfer-rep2-request2.json` |
| `8e1f4d8110739c8cf363f0be96e5696c32813ea1c88b981ac41c8dd2c1e61d9f` | 16863 | `attempt-a/ninfer-rep2-requests.jsonl` |
| `83b53cbd2ecafa2ac59120718cf795c5b7cf00fa3605d61d7191b1c03ec6df6a` | 901 | `attempt-a/ninfer-rep3-request1.json` |
| `fa713c00c1db0814985cfff75cd4291d347bba86e016521b69c3d4f7c68986ff` | 911 | `attempt-a/ninfer-rep3-request2.json` |
| `925705d060971035dc7ccb17ce506a359f5d67a6e6057ecc1c5e36b4bd989536` | 16983 | `attempt-a/ninfer-rep3-requests.jsonl` |
| `f904cd9f6b5a1bf4cd386766b20d0230472968a713ace2f8242ef8341405b163` | 386 | `attempt-1-failed/input.json` |
| `92fd06afaeeb210213dc090a0e39f22a924de7865e62a57491af40cd944f11dc` | 894 | `attempt-1-failed/ninfer-rep1-request1.json` |
| `8c3b369995408b6fe07139afd81d7eeb8190d80297e6465b3a9d0591b0e0e844` | 894 | `attempt-1-failed/ninfer-rep1-request2.json` |
| `53bb2ad31d6bc2432052bd2b419f3a49ded0bdc2715132806fa9dcc4cb90634f` | 16873 | `attempt-1-failed/ninfer-rep1-requests.jsonl` |
| `7c0c7d151c87ee5d768285d01f1177129e53127f0e1b59cdb40e9e7a9486485b` | 150648 | `attempt-a/wiki-32k.txt` |
| `7c0c7d151c87ee5d768285d01f1177129e53127f0e1b59cdb40e9e7a9486485b` | 150648 | `attempt-1-failed/wiki-32k.txt` |
| `f249554f85f0942e54cad43f027fdf61c50afb3e0948d8d99769413bc180808a` | 2991 | `fp16v-gap-a.sh` |
| `c3522be2ecc27bda0db4346f54bdae1abeb7341a6a4d129ad937a64fe8bc9b81` | 14739 | `fp16v-gap-a.py` |
| `276611489b060abfca9ee3838a6c33df96228a16e5f2232225e7c6049f5a247` | 2691 | `fp16v-gap-a.console.log` |

The three NInfer `.nsys-rep` hashes above match the entries in
`attempt-a/raw-reports.json`; the Ours Nsight reports and all SQLite exports
remain archived at the Carrack receipt source.
