# FP8 context4096 decode quality

The default FP8 decode stack passed all nine comparison gates over four domains
and 49,148 scored targets at context4096/stride2048. Mean NLL is
1.4584053084703024, versus exact-control 1.4644260935445703 and pinned same-KV
NInfer 1.4639748050100432. Relative NLL improves by 0.4111% against control and
0.3804% against NInfer. Every domain improves. Targets losing more than two nats
account for 0.02645%, below the established 0.1% ceiling.

The summary separately checks the requested overall NLL ceiling of +0.1%.
The raw comparator retains its historical +0.5% threshold; neither threshold
nor any numerical tolerance was weakened. All four candidate/repeat score
files are byte-identical under parent `cmp` checks. Each contains 12,287
complete 524-byte records, and all four full-vocabulary logit hashes match.
Model identity, corpus hashes, FP8 dispatch, and actual decode graph counts
match between candidate and repeat: one capture, 49,132 launches, and 49,131
replays. Canonical target arithmetic was disabled.

The repeat finished before the user-authorized Carrack reboot. Its manifest
was flushed before shutdown. After the confirmed reboot and quiet period,
the CPU comparator used the preserved outputs without repeating inference:

```sh
bash /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/inputs/adjudicate-recovered-decode.sh
```

The command exited zero. `quality-fp8-context4096-decode-summary.json` binds
its inputs, record comparisons, and raw results. Scorer elapsed time is not
model throughput. This result does not establish exact cross-engine weight
or tokenizer-ID equivalence, canonical arithmetic quality, other KV/window
rows, degeneration continuations, complete safety, or matched performance.
