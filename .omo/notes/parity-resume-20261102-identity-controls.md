# Fresh default identity controls on Carrack

These are four bounded native controls, not C1 completion or a default promotion.
Parent ran them serially on GPU0 RTX 5090 under `/tmp/mesh-specialize-gpu0.lock`.
Runtime is frozen `attention-bundle-d712954489`; reviewed runner overlay is
`inputs/qualification-admission-a4f1377cf7`. Local checkpoint is `916abf98d`.

## Invocation and provenance

```bash
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
R=$RT/tmp/ulw-resume-20261102.sg9xp3
RUNNER_E=$RT/inputs/qualification-admission-a4f1377cf7 \
IDENTITY_VARIANT=default \
bash "$R/inputs/default-identity-diagnostic.sh" "$RT" \
  "$RT/evidence/identity-default-polaris-20261102-0533"
```

Repeat with `fiverow-off`, `verify-baseline`, and `canonical-control`, using the
corresponding distinct root. The deployed script is the unchanged local
`.omo/notes/default-identity-diagnostic.sh` from `916abf98d`. Each case is fresh,
BF16, eager, 2047 prompt tokens, chunk 2048, capacity 40960, depth 4, 16 outputs.
Original command, native exit, environment, input hashes and state chunks remain
in each root. Monitor `mon_YJNBCFVXTQ3QKY3X` / `bash_7` captured original exits.

All ten frozen bundle checksum entries passed. Runner SHA-256 is
`85ac2643c592302efdf26e12b0f718eb27f38077df8c2112b7ee2dd778ebdba3`.
Model weights are
`74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`.
GPU UUID is `GPU-80ded6bd-1a89-2628-3d94-902187dbab1d`, driver 615.78.08.

## Observed results

| Variant | Native exit | Native all_passed | Same-state serial/batched IDs | First accepted state mismatch |
| --- | --- | --- | --- | --- |
| default | 1 | false | equal in every round | layers.00.gdn.history byte 1718, 229 versus 228 |
| fiverow-off | 1 | false | equal in every round | layers.00.gdn.history byte 1718, 229 versus 228 |
| verify-baseline | 1 | false | unequal in round 0 | layers.00.gdn.history byte 0, 155 versus 157 |
| canonical-control | 0 | true | equal in every round | none, accepted and full state comparisons null in all four rounds |

The ordinary vector is identical in all four controls:

```text
[248046,198,248045,20438,248046,198,248045,248068,198,760,1156,682,3766,264,20438,883]
```

Default and fiverow-off speculative vectors are identical:

```text
[248046,198,248045,20438,248046,198,248045,248068,198,760,1156,682,3766,264,1248,20438]
```

Verify-baseline speculative vector is:

```text
[248046,198,248045,248045,248068,198,760,1156,682,3766,264,33073,20438,883,1507,35188]
```

Canonical-control speculative vector equals the ordinary vector, including
index 14 token 20438. Unlike the earlier separate-GDN observation, this bounded
control preserves the default ordinary target. It does not isolate which
canonical operation is necessary, prove broader ordinary equivalence, or
establish performance acceptance.

Round 0 accepted two proposals and committed three inputs: target cursor moves
from base 2047 through verify 2052 to fold 2050. The oldest history row is
therefore the first new projected QKV row, not saved prehistory. The mismatch at
byte 1718 belongs to BF16 channel 859 of that projected row. This narrows
provenance; it does not by itself distinguish projection arithmetic from its
publication/copying or prove the first chronological divergence.

## Original case hashes

Each hash binds `native/case-0000.json` beneath the named evidence root.

| Root basename | SHA-256 |
| --- | --- |
| identity-default-polaris-20261102-0533 | 445dfae68b629dfe97fa19aaf4efce961a025f12ea4e7462cdc1e88fe4217208 |
| identity-fiverow-off-polaris-20261102-0533 | bcac0da97db77da1f559fd0e74e6e13d2998a36d5b4a9d21eadd9c8cf69207c9 |
| identity-verify-baseline-polaris-20261102-0533 | c1faded1d979d198f45b4e4577ad5896b8a5d9ca5d787690986a0c01dfac3711 |
| identity-canonical-control-polaris-20261102-0533 | d4acffe14f6a956f88aea58d0656e41d64363a7cbd88708d7217d918c42a6a50 |

## Postchecks and cleanup

All four service and container before/after comparisons exited zero. The chain
exited zero only because it deliberately continued after failed native controls;
the native exits above remain authoritative. Its final `lslocks` check found no
mesh-specialize lock holder, and `nvidia-smi --query-compute-apps` listed none.
No service was started or reconfigured. `comfyui-mcp` remains off.

After native processes exited, the parent removed only each new root's `tmp`,
`cuda`, and `cache` directories, checking each was a nonsymlink directory first
and absent afterward. All four native case reports and input manifests were
rechecked present. Raw states, failed reports, commands and exits are retained.
The remote run root remains needed by the following independent QK run.

The historical fiverow root has no exit receipt and remains interrupted. It was
not overwritten or relabeled by this fresh result. The failed attempt to find
the status script inside frozen source was corrected by deploying its inspected
current copy into owned scratch; no frozen source file was changed.

`kb: none`: diagnostic evidence only; no engine or kernel implementation changed.
