# Stale evidence inventory (2026-10-31, read-only)

Carrack /data/parity4-evidence-20261025 is 262G. Classes:
- KEEP: current bundle 5e82392666, live racecheck/qualification inputs, or referenced by a live chain script.
- REFERENCED: named in a committed KNOWLEDGE file (a finding or evidence doc cites the path). Removing it breaks a citation; keep unless the citing doc is updated.
- SAFE (candidate): not named in any committed file or live script, AND its candidate stem appears in a committed finding that records the result.
- CHECK: not named anywhere committed and no finding records it; it may be the only evidence.

| class | location | size | modified | dir | committed refs | finding match |
|---|---|---|---|---|---|---|
| KEEP | /data | 44G | 2026-10-29 | qualification-core-head-fb5ae9ecbc | 2 |  |
| KEEP | /data | 26G | 2026-10-31 | gdn-repro2-20261031 | 2 |  |
| KEEP | /data | 21G | 2026-10-31 | racecheck-full-5e82392666 | 0 |  |
| KEEP | /data | 3.6G | 2026-10-30 | mtpops2-20261030 | 3 |  |
| KEEP | /data | 2.3G | 2026-10-31 | capcov-probe | 1 |  |
| KEEP | /data | 1.9G | 2026-10-30 | vattnfix3-20261030 | 1 |  |
| KEEP | run tree | 1.3G | 2026-10-31 | final-tree-5e82392666 | 0 |  |
| KEEP | /data | 1.2G | 2026-10-31 | racecheck-case-nsys-20261031 | 5 |  |
| KEEP | run tree | 774M | 2026-10-30 | final-tree-42800f6278 | 0 |  |
| KEEP | run tree | 530M | 2026-10-31 | final-tree-5e82392666.tar | 0 |  |
| KEEP | run tree | 35M | 2026-10-30 | final-bundle-42800f6278 | 0 |  |
| KEEP | run tree | 35M | 2026-10-31 | final-bundle-5e82392666 | 2 |  |
| KEEP | /data | 34M | 2026-10-30 | fp8ml-20261030 | 1 |  |
| KEEP | /data | 32M | 2026-10-30 | gdn-20261030 | 2 |  |
| KEEP | run tree | 32M | 2026-10-25 | bundle | 5210 |  |
| KEEP | /data | 29M | 2026-10-30 | fp8vattn-20261030 | 1 |  |
| KEEP | /data | 5.1M | 2026-10-30 | final-parity-42800f6278 | 0 |  |
| KEEP | /data | 5.1M | 2026-10-31 | final-parity-5e82392666 | 0 |  |
| KEEP | /data | 432K | 2026-10-29 | qualification-rest2-head-fb5ae9ecbc | 0 |  |
| KEEP | /data | 224K | 2026-10-25 | pinned-reference-quality | 1 |  |
| REFERENCED | /data | 24G | 2026-10-25 | canonical-full-boundaries-v2 | 3 |  |
| REFERENCED | /data | 16G | 2026-10-25 | interleaving-four-partitions | 2 |  |
| REFERENCED | /data | 7.4G | 2026-10-31 | gdn-disc-20261031 | 1 |  |
| REFERENCED | /data | 6.4G | 2026-10-26 | combined-shared-boundaries | 6 |  |
| REFERENCED | /data | 6.3G | 2026-10-28 | chunk-head-hidden-equivalence | 2 |  |
| REFERENCED | /data | 6.2G | 2026-10-25 | canonical-target-both-kv | 4 |  |
| REFERENCED | /data | 5.7G | 2026-10-26 | retry3-canonical-edges | 35 |  |
| REFERENCED | /data | 4.5G | 2026-10-26 | retry3-shared-down-model | 17 |  |
| REFERENCED | /data | 4.5G | 2026-10-26 | retry3-shared-swiglu-model | 9 |  |
| REFERENCED | /data | 3.6G | 2026-10-30 | mtpfc-san-20261030 | 1 |  |
| REFERENCED | /data | 3.0G | 2026-10-30 | devprop-20261031 | 1 |  |
| REFERENCED | /data | 2.2G | 2026-10-25 | canonical-target-graphs | 1 |  |
| REFERENCED | /data | 2.0G | 2026-10-25 | qualification-bf16-eager-short | 2 |  |
| REFERENCED | /data | 1.9G | 2026-10-25 | qualification-bounded-entry | 2 |  |
| REFERENCED | /data | 1.8G | 2026-10-30 | readchain-20261030 | 1 |  |
| REFERENCED | /data | 1.8G | 2026-10-30 | vattnfix-eager-20261030 | 1 |  |
| REFERENCED | /data | 922M | 2026-10-25 | storage-proof | 2 |  |
| REFERENCED | /data | 868M | 2026-10-29 | ninfer-nsys-node-mtp4-8192-20261029 | 6 |  |
| REFERENCED | /data | 837M | 2026-10-29 | ninfer-nsys-mtp4-8192-20261029 | 5 |  |
| REFERENCED | /data | 599M | 2026-10-29 | canonical-short-eos-discovery-20261029 | 3 |  |
| REFERENCED | /data | 476M | 2026-10-30 | vattn-san-20261030 | 1 |  |
| REFERENCED | /data | 383M | 2026-10-26 | deferred-remaining-long-quality | 6 |  |
| REFERENCED | /data | 383M | 2026-10-31 | prefill-attn-ncu-20261031b | 2 |  |
| REFERENCED | /data | 297M | 2026-10-30 | vattn-nll-20261030 | 1 |  |
| REFERENCED | /data | 273M | 2026-10-29 | quality-fp8-default-20261029 | 14 |  |
| REFERENCED | /data | 236M | 2026-10-29 | qualification-integration-core-b-20261029 | 1 |  |
| REFERENCED | /data | 204M | 2026-10-30 | mtpfc-nll-20261030 | 1 |  |
| REFERENCED | /data | 131M | 2026-10-29 | ours-nsys-verify-mtp4-8192-20261029-DxJYXx | 7 |  |
| REFERENCED | /data | 129M | 2026-10-30 | reattr-head-e7f863fe14-20261030 | 2 |  |
| REFERENCED | /data | 124M | 2026-10-25 | quality-default-fp8-c4096 | 1 |  |
| REFERENCED | /data | 99M | 2026-10-29 | quality-fp8-8192-candidate-20261029 | 4 |  |
| REFERENCED | /data | 84M | 2026-10-29 | ours-prefill-nsys-20261029 | 3 |  |
| REFERENCED | /data | 76M | 2026-10-26 | completed-quality-archives | 2 |  |
| REFERENCED | /data | 57M | 2026-10-31 | stack-20261031 | 1 |  |
| REFERENCED | /data | 56M | 2026-10-31 | pattn-sts-ab-20261031 | 1 |  |
| REFERENCED | run tree | 51M | 2026-10-25 | shared-swiglu-operator-bundle | 3 |  |
| REFERENCED | /data | 50M | 2026-10-25 | quality-default-fp8-short | 3 |  |
| REFERENCED | /data | 50M | 2026-10-30 | san2-20261030 | 2 |  |
| REFERENCED | /data | 45M | 2026-10-29 | fp8-shared-register-cap | 1 |  |
| REFERENCED | /data | 35M | 2026-10-30 | splitk3-20261030 | 1 |  |
| REFERENCED | run tree | 35M | 2026-10-29 | fp8-r80-bundle | 1 |  |
| REFERENCED | /data | 34M | 2026-10-30 | fquant-ab-20261030 | 1 |  |
| REFERENCED | run tree | 34M | 2026-10-25 | serial-parity-runner-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-25 | shared-down-control-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-25 | shared-down-safety-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-25 | fc-actual-control-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | shared-swiglu-model-bundle | 6 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | fc-c8-pipeline-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | real-weight-clock-bundle | 1 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | boundary-loader-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | down-family-bundle | 3 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | captured-stem-bundle | 2 |  |
| REFERENCED | run tree | 34M | 2026-10-26 | head-equiv-bundle | 1 |  |
| REFERENCED | run tree | 34M | 2026-10-29 | head-bundle-fb5ae9ecbc | 1 |  |
| REFERENCED | run tree | 34M | 2026-10-29 | head-bundle-a5e57a21db | 6 |  |
| REFERENCED | run tree | 34M | 2026-10-29 | restore-cand-bundle | 1 |  |
| REFERENCED | /data | 33M | 2026-10-30 | fp8draft-20261031 | 1 |  |
| REFERENCED | /data | 33M | 2026-10-30 | pdl2-20261030 | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | canonical-shared-bundle | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | canonical-target-bundle | 2 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | canonical-shared-unrolled-bundle | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | runtime-score-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | runtime-oracle-bundle | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | canonical-safety-bundle | 2 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | stochastic-runtime-bundle | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | sampled-bench-bundle | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | boundary-storage-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | fc-vector-bundle | 1 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | context-vmm-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | paged-target-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | paged-fork-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | nvfp4-shared-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | paged-explicit-graph-bundle | 3 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | sampling-topk-bundle | 2 |  |
| REFERENCED | run tree | 33M | 2026-10-25 | nvfp4-shared-guards-bundle | 1 |  |
| REFERENCED | /data | 32M | 2026-10-30 | fiverow-20261030b | 1 |  |
| REFERENCED | /data | 32M | 2026-10-30 | pdlv2-20261031 | 1 |  |
| REFERENCED | /data | 32M | 2026-10-29 | w4attn-request-ab-20261029-d91jLj | 1 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | gdn-window-bundle | 7 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | gdn-t5-bundle | 5 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | storage-bundle | 4 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | storage-compact-bundle | 3 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | interleaving-bundle | 1 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | canonical-fp8-bundle | 2 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | canonical-attention-bundle | 1 |  |
| REFERENCED | run tree | 32M | 2026-10-25 | canonical-operators-bundle | 2 |  |
| REFERENCED | /data | 31M | 2026-10-29 | verify-bw-ncu-nvfp4-20261029 | 1 |  |
| REFERENCED | run tree | 31M | 2026-10-25 | control-bundle | 4 |  |
| REFERENCED | /data | 29M | 2026-10-30 | mtpatt-20261031 | 1 |  |
| REFERENCED | /data | 28M | 2026-10-30 | mtpops3-20261030 | 1 |  |
| REFERENCED | /data | 28M | 2026-10-29 | vattn-20261029 | 1 |  |
| REFERENCED | /data | 26M | 2026-10-30 | autofix-20261030 | 1 |  |
| REFERENCED | /data | 26M | 2026-10-31 | prefill-attn-ncu-20261031 | 2 |  |
| REFERENCED | /data | 25M | 2026-10-30 | fiverow-20261030 | 1 |  |
| REFERENCED | /data | 25M | 2026-10-30 | fp8ml-san-20261030 | 1 |  |
| REFERENCED | /data | 25M | 2026-10-30 | san3-20261030 | 1 |  |
| REFERENCED | /data | 20M | 2026-10-29 | verify-bw-ncu-nvfp4-prefetch-20261029 | 1 |  |
| REFERENCED | /data | 16M | 2026-10-29 | nvfp4-depth2-operator | 1 |  |
| REFERENCED | /data | 16M | 2026-10-29 | nvfp4-pipe-operator | 2 |  |
| REFERENCED | run tree | 16M | 2026-10-29 | nvfp4-depth1-bundle | 1 |  |
| REFERENCED | /data | 11M | 2026-10-29 | mtpfc-20261029 | 1 |  |
| REFERENCED | /data | 9.4M | 2026-10-29 | fp8-r80-operator | 1 |  |
| REFERENCED | /data | 9.3M | 2026-10-25 | canonical-fp8-safety | 4 |  |
| REFERENCED | /data | 9.1M | 2026-10-29 | fp8-swiglu-bulk-prefill-ab-20261029 | 1 |  |
| REFERENCED | /data | 6.7M | 2026-10-29 | default-vs-canonical-request-ab | 2 |  |
| REFERENCED | /data | 6.6M | 2026-10-29 | fp8-r80-request-ab | 3 |  |
| REFERENCED | /data | 6.6M | 2026-10-29 | shared-fp8-request-ab | 1 |  |
| REFERENCED | /data | 4.4M | 2026-10-25 | canonical-operators | 6 |  |
| REFERENCED | /data | 4.4M | 2026-10-29 | nvfp4-swiglu-t5-depth2 | 1 |  |
| REFERENCED | /data | 3.2M | 2026-10-25 | canonical-fp8-operator | 1 |  |
| REFERENCED | /data | 3.1M | 2026-10-29 | session-zero-ttft-ab-20261029 | 2 |  |
| REFERENCED | /data | 1.8M | 2026-10-29 | default-mtp-vs-plain-ids-20261029 | 8 |  |
| REFERENCED | /data | 1.5M | 2026-10-25 | post-reboot-shared-down | 2 |  |
| REFERENCED | /data | 1.4M | 2026-10-25 | generation-quality-exact-control | 2 |  |
| REFERENCED | /data | 1.2M | 2026-10-25 | post-reboot-shared-swiglu | 2 |  |
| REFERENCED | /data | 936K | 2026-10-25 | canonical-bounded-safety | 2 |  |
| REFERENCED | /data | 752K | 2026-10-29 | sched-prefix-bEhfyHeQ | 1 |  |
| REFERENCED | /data | 488K | 2026-10-29 | restore-check-jJSiq6mM | 1 |  |
| REFERENCED | /data | 412K | 2026-10-29 | ninfer-self-identity-20261029 | 8 |  |
| REFERENCED | /data | 336K | 2026-10-30 | adapter-cap-20261030 | 1 |  |
| REFERENCED | /data | 248K | 2026-10-25 | sampled-bench-proof | 1 |  |
| REFERENCED | /data | 236K | 2026-10-25 | sampling-real-logit-oracle | 1 |  |
| REFERENCED | /data | 188K | 2026-10-25 | exact-control-smoke | 5 |  |
| REFERENCED | /data | 176K | 2026-10-25 | canonical-bf16-operator | 1 |  |
| REFERENCED | /data | 168K | 2026-10-26 | restart2-canonical-edges | 1 |  |
| REFERENCED | /data | 24K | 2026-10-25 | post-reboot-fc-control | 1 |  |
| REFERENCED | /data | 20K | 2026-10-26 | combined-boundary-admission-recovery | 3 |  |
| REFERENCED | /data | 20K | 2026-10-29 | kernel-gap-t5-20261029-sTWpXK | 1 |  |
| REFERENCED | /data | 20K | 2026-10-26 | remaining-long-quality | 6 |  |
| REFERENCED | /data | 4.0K | 2026-10-26 | canonical-short-eos-discovery | 4 |  |
| REFERENCED | /data | 0 | 2026-10-26 | boundary-loader-smoke | 4 |  |
| REFERENCED | /data | 0 | 2026-10-25 | canonical-full-boundaries | 3 |  |
| REFERENCED | /data | 0 | 2026-10-25 | canonical-score-smoke | 1 |  |
| REFERENCED | /data | 0 | 2026-10-26 | captured-stem-pipeline-comparison | 2 |  |
| REFERENCED | /data | 0 | 2026-10-26 | fc-c8-pipeline-operator-safety | 1 |  |
| REFERENCED | /data | 0 | 2026-10-25 | fc-vector-actual-window-control | 1 |  |
| REFERENCED | /data | 0 | 2026-10-25 | live-runtime-proof-v3 | 1 |  |
| REFERENCED | /data | 0 | 2026-10-25 | live-runtime-proof | 2 |  |
| REFERENCED | /data | 0 | 2026-10-26 | real-weight-clock-batch | 5 |  |
| REFERENCED | /data | 0 | 2026-10-25 | runtime-proof | 6 |  |
| REFERENCED | /data | 0 | 2026-10-25 | shared-swiglu-operator | 3 |  |
| REFERENCED | /data | 0 | 2026-10-25 | shared-token-rejected-guards | 1 |  |
| REFERENCED | /data | 0 | 2026-10-26 | verify-down-family-comparison | 3 |  |
| REFERENCED | /data | 0 | 2026-10-26 | verify-down-family-strict-safety | 1 |  |
| CHECK | /data | 8.3G | 2026-10-30 | gdn-glitch-repro-20261030 | 0 |  |
| CHECK | /data | 6.3G | 2026-10-28 | chunk-head-equivalence-canonical-on | 0 |  |
| CHECK | /data | 6.3G | 2026-10-28 | chunk-head-hidden-equivalence-failed-extent-20261029 | 0 |  |
| CHECK | /data | 5.2G | 2026-10-31 | prefill-attn-san-20261031 | 0 |  |
| SAFE | /data | 3.9G | 2026-10-30 | pdlvsan2-20261031 | 0 | pdl-verify-20261030.md |
| CHECK | /data | 3.6G | 2026-10-30 | mtpattauto-20261031 | 0 |  |
| CHECK | /data | 2.9G | 2026-10-26 | recovered-paged-fork | 0 |  |
| CHECK | /data | 2.9G | 2026-10-25 | runtime-proof-v2 | 0 |  |
| CHECK | /data | 2.6G | 2026-10-31 | quality-rows-5826883463 | 0 |  |
| CHECK | /data | 2.5G | 2026-10-31 | pattn-sts-san-20261031 | 0 |  |
| CHECK | /data | 2.3G | 2026-10-26 | canonical-midround-eos-discovery | 0 |  |
| CHECK | /data | 1.7G | 2026-10-31 | racecheck-split-20261031 | 0 |  |
| CHECK | run tree | 1.3G | 2026-10-31 | final-tree-5826883463 | 0 |  |
| CHECK | /data | 1.2G | 2026-10-26 | recovered-live-runtime-v3 | 0 |  |
| CHECK | /data | 1.1G | 2026-10-25 | canonical-target-original-budget | 0 |  |
| CHECK | /data | 1.1G | 2026-10-31 | coverage-tool-probe | 0 |  |
| CHECK | /data | 1.1G | 2026-10-31 | fusedfix-state-20261031 | 0 |  |
| SAFE | /data | 943M | 2026-10-31 | prefill-attn-ncu-20261031d | 0 | prompt-q-bank-conflicts-20261031.md |
| SAFE | /data | 930M | 2026-10-31 | prefill-attn-ncu-20261031c | 0 | prompt-q-bank-conflicts-20261031.md |
| CHECK | /data | 891M | 2026-10-25 | stochastic-runtime-proof | 0 |  |
| CHECK | /data | 701M | 2026-10-29 | xid13-fp8-auto-batch-replay | 0 |  |
| CHECK | /data | 686M | 2026-10-25 | storage-proof-compact | 0 |  |
| CHECK | /data | 671M | 2026-10-31 | racecheck-dump-probe | 0 |  |
| SAFE | /data | 626M | 2026-10-30 | pdlv-20261030 | 0 | pdl-verify-20261030.md |
| SAFE | /data | 625M | 2026-10-30 | pdlvsan-20261031 | 0 | pdl-verify-20261030.md |
| CHECK | /data | 625M | 2026-10-30 | vattnfix-20261030 | 0 |  |
| CHECK | /data | 625M | 2026-10-30 | vattnfix2-20261030 | 0 |  |
| CHECK | run tree | 530M | 2026-10-31 | final-tree-5826883463.tar | 0 |  |
| CHECK | /data | 298M | 2026-10-25 | live-runtime-proof-v2 | 0 |  |
| CHECK | /data | 117M | 2026-10-29 | xid13-wide-v7O2I5aX | 0 |  |
| CHECK | /data | 53M | 2026-10-28 | exact-best-kernel-profile | 0 |  |
| SAFE | /data | 51M | 2026-10-30 | dead-identity-20261030 | 0 | decode-codegen-20261011.md, fp8-prefill-splitk-qkv-20261030.md |
| CHECK | /data | 35M | 2026-10-31 | bf16-prefill-bisect-20261031 | 0 |  |
| CHECK | run tree | 35M | 2026-10-28 | ninfer-job-bundle | 0 |  |
| CHECK | run tree | 35M | 2026-10-31 | final-bundle-5826883463 | 0 |  |
| CHECK | run tree | 34M | 2026-10-25 | shared-down-model-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-25 | shared-token-guards-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-26 | fc-vector-full-chunk-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-26 | fc-vector-application-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-26 | fc-vector-safety-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-26 | explicit-graph-receipt-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-28 | fp8-shared-bundle | 0 |  |
| CHECK | run tree | 34M | 2026-10-28 | fp8-shared-wire-bundle | 0 |  |
| CHECK | /data | 33M | 2026-10-31 | prefill-attn-ab-20261031 | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | canonical-target-receipt-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | canonical-bf16-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | canonical-target-both-kv-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | runtime-proof-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | runtime-live-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | runtime-live-fixed-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | fc-vector-timing-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-25 | raw-receipt-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-26 | canonical-runtime-isolated-bundle | 0 |  |
| CHECK | run tree | 33M | 2026-10-29 | canonical-integration-bundle | 0 |  |
| SAFE | run tree | 32M | 2026-10-25 | margin-bundle | 0 | ninfer-runtime-deep-dive.md, persistent-residency.md |
| CHECK | run tree | 32M | 2026-10-25 | canonical-fp8-timing-bundle | 0 |  |
| SAFE | /data | 28M | 2026-10-30 | mtpdec-20261030 | 0 | gdn-verify-prepare-20261030.md |
| CHECK | /data | 25M | 2026-10-30 | pdl-20261030 | 0 |  |
| CHECK | /data | 25M | 2026-10-25 | quality-default-fp8-short-repeat | 0 |  |
| CHECK | /data | 25M | 2026-10-30 | san4-20261030 | 0 |  |
| CHECK | /data | 25M | 2026-10-30 | san5-20261030 | 0 |  |
| SAFE | /data | 25M | 2026-10-30 | splitk2-20261030 | 0 | fp8-prefill-splitk-qkv-20261030.md, fp8-tail-splitk-20261014.md |
| CHECK | /data | 24M | 2026-10-29 | verify-bw-ncu-20261029 | 0 |  |
| CHECK | /data | 21M | 2026-10-29 | verify-bw-ncu-model-20261029 | 0 |  |
| CHECK | /data | 19M | 2026-10-29 | xid13-fp8-32767-repro | 0 |  |
| CHECK | /data | 19M | 2026-10-29 | xid13-instrumented-Jk7AZ8zw | 0 |  |
| CHECK | run tree | 16M | 2026-10-29 | nvfp4-pipe-bundle | 0 |  |
| CHECK | run tree | 16M | 2026-10-29 | nvfp4-depth2-bundle | 0 |  |
| CHECK | /data | 9.3M | 2026-10-29 | nvfp4-prefetch-perentry | 0 |  |
| CHECK | /data | 9.2M | 2026-10-25 | canonical-add-safety | 0 |  |
| CHECK | /data | 9.0M | 2026-10-29 | nvfp4-down-simt1-operator | 0 |  |
| CHECK | /data | 6.6M | 2026-10-26 | combined-shared-mlp | 0 |  |
| CHECK | /data | 6.3M | 2026-10-28 | fp8-shared-tokens-operator | 0 |  |
| CHECK | /data | 5.1M | 2026-10-31 | final-parity-5826883463 | 0 |  |
| CHECK | /data | 3.6M | 2026-10-26 | recovered-live-parity-producer-proof | 0 |  |
| CHECK | /data | 3.2M | 2026-10-25 | canonical-fp8-timing | 0 |  |
| CHECK | /data | 2.5M | 2026-10-26 | fc-vector-full-chunk-model-proof | 0 |  |
| CHECK | /data | 2.3M | 2026-10-25 | canonical-nvfp4-safety | 0 |  |
| CHECK | /data | 1.2M | 2026-10-25 | canonical-shared-operator | 0 |  |
| CHECK | /data | 1.2M | 2026-10-25 | canonical-shared-unrolled-operator-v2 | 0 |  |
| CHECK | /data | 1.2M | 2026-10-29 | peak-memory-ninfer-vs-ours-20261029 | 0 |  |
| CHECK | /data | 980K | 2026-10-25 | canonical-target-request-pairs | 0 |  |
| CHECK | /data | 580K | 2026-10-26 | recovered-stochastic-reuse | 0 |  |
| CHECK | /data | 532K | 2026-10-26 | recovered-paged-target | 0 |  |
| CHECK | /data | 516K | 2026-10-28 | ninfer-job-one-cell | 0 |  |
| SAFE | /data | 484K | 2026-10-29 | sched-prefix-TWncpJEi | 0 | scheduler-prefix-sequence-20261029.md |
| CHECK | /data | 308K | 2026-10-26 | recovered-paged-explicit-graph | 0 |  |
| CHECK | /data | 236K | 2026-10-26 | recovered-sampling-topk | 0 |  |
| CHECK | /data | 224K | 2026-10-26 | restart2-raw-identity | 0 |  |
| CHECK | /data | 188K | 2026-10-28 | ninfer-mtp4-8192-frozen-prompt | 0 |  |
| CHECK | /data | 188K | 2026-10-28 | ninfer-mtp4-8192-reference | 0 |  |
| CHECK | /data | 188K | 2026-10-29 | qualification-integration-core-20261029 | 0 |  |
| CHECK | /data | 160K | 2026-10-26 | batched-combined-stack-racecheck | 0 |  |
| CHECK | /data | 152K | 2026-10-25 | canonical-attention-safety | 0 |  |
| CHECK | /data | 144K | 2026-10-30 | qualification-rest3-head-fb5ae9ecbc | 0 |  |
| CHECK | /data | 140K | 2026-10-29 | qualification-rest-head-fb5ae9ecbc | 0 |  |
| CHECK | /data | 76K | 2026-10-25 | canonical-attention-operator | 0 |  |
| CHECK | /data | 56K | 2026-10-25 | post-reboot-raw-identity | 0 |  |
| CHECK | /data | 32K | 2026-10-25 | quality-fp8-c4096-verify-early-comparison | 0 |  |
| CHECK | /data | 28K | 2026-10-26 | fc-vector-focused-safety | 0 |  |
| CHECK | /data | 28K | 2026-10-25 | quality-fp8-c4096-decode-post-reboot | 0 |  |
| CHECK | /data | 24K | 2026-10-26 | restart2-shared-down-model | 0 |  |
| CHECK | /data | 24K | 2026-10-26 | shared-swiglu-model-proof | 0 |  |
| CHECK | /data | 20K | 2026-10-25 | canonical-edge-qualification | 0 |  |
| CHECK | /data | 20K | 2026-10-25 | post-reboot-canonical-edges | 0 |  |
| CHECK | /data | 20K | 2026-10-25 | racecheck-norm-bounded | 0 |  |
| CHECK | /data | 12K | 2026-10-29 | helper-verify-attribution-20261029 | 0 |  |
| CHECK | /data | 12K | 2026-10-28 | ninfer-adapter-smoke-2 | 0 |  |
| CHECK | /data | 12K | 2026-10-28 | ninfer-adapter-smoke-3 | 0 |  |
| CHECK | /data | 12K | 2026-10-28 | ninfer-adapter-smoke-4 | 0 |  |
| CHECK | /data | 12K | 2026-10-28 | ninfer-adapter-smoke | 0 |  |
| CHECK | /data | 12K | 2026-10-26 | restart2-shared-token-rejected-guards | 0 |  |
| CHECK | /data | 8.0K | 2026-10-26 | combined-boundaries-remaining-three | 0 |  |
| CHECK | /data | 8.0K | 2026-10-25 | model-racecheck-keepalive | 0 |  |
| CHECK | /data | 8.0K | 2026-10-26 | recovered-canonical-score-smoke-corpus-fixed | 0 |  |
| SAFE | /data | 8.0K | 2026-10-29 | w4attn-request-ab-20261029-nBCMII | 0 | fp8-attention-w4-20261029.md |
| CHECK | /data | 4.0K | 2026-10-26 | canonical-runtime-isolated-model | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | canonical-shared-unrolled-operator | 0 |  |
| CHECK | /data | 0 | 2026-10-26 | combined-canonical-fp8-quality | 0 |  |
| CHECK | /data | 0 | 2026-10-26 | explicit-graph-replay-receipts | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | fc-vector-operator-timing | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | fc-vector-operator | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | live-parity-producer-proof | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | nvfp4-down-shared-actual-control | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | nvfp4-down-shared-guards-operator | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | nvfp4-down-shared-operator | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | paged-explicit-graph-proof | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | paged-target-fork-proof | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | paged-target-model-proof | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | post-reboot-shared-down-model | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | post-reboot-shared-token-rejected-guards | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | quality-fp8-c4096-decode-early-comparison | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | raw-resource-identity-proof | 0 |  |
| CHECK | /data | 0 | 2026-10-26 | recovered-canonical-score-smoke | 0 |  |
| CHECK | /data | 0 | 2026-10-25 | sampling-topk-real-logit-oracle | 0 |  |
| SAFE | /data | 0 | 2026-10-30 | splitk-20261030 | 0 | fp8-prefill-splitk-qkv-20261030.md, fp8-tail-splitk-20261014.md |
| CHECK | /data | 0 | 2026-10-25 | stochastic-teacher-reuse | 0 |  |
| CHECK | /data | 0 | 2026-10-29 | vattn-nll-20261029 | 0 |  |

Totals (G): CHECK 56.6, KEEP 102.8, REFERENCED 105.7, SAFE 7.2

## Carrack run tree tmp/ (47G)
Mostly per-candidate cargo target dirs (build caches, regenerable; the final bundle is already built and copied):
```
5.6G	target
1.6G	target-d5f
3.2G	target-dead
1.7G	target-devprop
288M	target-final-42800f6278
290M	target-final-5826883463
290M	target-final-5e82392666
1.2G	target-five2
1.8G	target-fiverow
1.7G	target-mtpatt-auto
1.7G	target-pattn
1.7G	target-pattn-sts
3.5G	target-pdl
1.8G	target-pdl2
1.7G	target-pdlv
1.7G	target-pdlv-auto
1.8G	target-splitk
74M	target-splitk-control
1.8G	target-splitk2
1.8G	target-splitk3
1.9G	target-stack
1.4G	target-zerogate
1.4G	target-zsplit
75M	target-zsplit-nvptx-zsplit
75M	target-zsplit-nvptx-zsplit-head
39G
6.9G

```

## Carrack /tmp: lock files (in use; keep until cleanup) and ~40 small omo/probe scripts (<5 KB each, SAFE).

## Local repo: no large stale files; .omo/notes/final-parity-prep.md and quality-rows.md describe the superseded 42800f6278 run (notes, not evidence).
