# Ordinary vs speculative token identity: ours (default stack) and NInfer

Date 2026-10-29. Carrack GPU0 RTX 5090. Prompt pg19-8k (8192 tokens, frozen),
256 greedy outputs, capacity 40960, chunk 2048.

| Engine | KV | MTP1 vs plain | MTP4 vs plain |
|---|---|---|---|
| NInfer 2c94555b (adapter, optimized head) | BF16 | identical | first divergence at token 4 |
| NInfer 2c94555b | FP8 | first divergence at token 163 | first divergence at token 40 |
| Ours, default stack (canonical off), HEAD 82a63baadc | BF16 | token 18 | token 40 |
| Ours, default stack | FP8 | token 133 | token 100 |

NInfer itself does not keep speculative output identical to ordinary decoding:
its MTP4 BF16 output differs from its own plain output at token 4. Ordinary/
speculative identity is therefore not an NInfer mechanism. Our canonical stack
(MESH_SPECIALIZE_CANONICAL_TARGET=on) keeps it and is the stricter option; the
default stack matches NInfer's behaviour class.

Evidence: /data/parity4-evidence-20261025/ninfer-self-identity-20261029,
/data/parity4-evidence-20261025/default-mtp-vs-plain-ids-20261029
(scripts RT/inputs/nself.sh, RT/inputs/idchk.sh).

```
55118a4c6c8d9eca995ef5037dafe092965f14ce1ef10b04aec7ea1535974d3e  ninfer-self-identity-20261029/bf16-s0.json
d43f34139c7e489d4fe547fd1840d779d29832e2b40dfa7adf3ce3d582803a15  ninfer-self-identity-20261029/bf16-s1.json
b4db3ffcf38afcf7b4f9257262b8b26c9d105f4057948c1ebea3649c07e61ec7  ninfer-self-identity-20261029/bf16-s4.json
9480dbdb1b367d3988918bb4d697022113a070ddcb7100cd333e69dccacca66c  ninfer-self-identity-20261029/fp8-s0.json
7214d91257ea17cf9e0c451cfb03da65ee7d7d371351f6142d4eb9d941533bdc  ninfer-self-identity-20261029/fp8-s1.json
5e6e99befba4c37eeb65621938f28cc81098482c467e2a8c0f1963ec9f7596b2  ninfer-self-identity-20261029/fp8-s4.json
de85a38448ab4eaa96589c97a7f6e8c7f2885742bc1a98e3eb329cfb72d4b174  default-mtp-vs-plain-ids-20261029/bf16-mtp1.json
74c803a6b2bf6c1cdc4f0e16817c2cb10044d1b969e2480c03b7907cc031bae7  default-mtp-vs-plain-ids-20261029/bf16-mtp4.json
811a57f410b60a0b851c8311d95ec73b217f1460908c454f3e642c8d3103b75a  default-mtp-vs-plain-ids-20261029/bf16-off.json
8f76624bac99f895efe6323b08d96108faa8fdd30bdf76203cf048c2af7cdff6  default-mtp-vs-plain-ids-20261029/fp8-mtp1.json
0c5241d4bbb51ddbdc8d1f5bb35cb2fd20d2c58cedf40278ca25b9876ecdae30  default-mtp-vs-plain-ids-20261029/fp8-mtp4.json
cd79ef3ebbd5dd36ed5019606710d6a7755efa3ed1b2224b14d666bedf207275  default-mtp-vs-plain-ids-20261029/fp8-off.json
98b0a9e2cb6365caeae89839aa31e0fb9289678712e224b4a914acba0d55805b  ninfer-self-identity-20261029/inputs.sha256
4f309744be59c4f61be38fadf0e6b91e82c26f2c76a951a66b13a63efc9f613d  default-mtp-vs-plain-ids-20261029/inputs.sha256
```
