# Recovered shared-kernel and FC operator measurements

All three operator runs completed before the accidental second reboot. Their
reports remain at the immutable paths bound by
`post-reboot-kernel-observations.json`; no completed measurement was rerun.
Parent checked every reported shared-kernel row against exact ordinary outputs,
independent FP64 bounds, two poison/permutation variants, and guard/alias checks.
Each shared operator passed 75 cases. These reports predate the separate rejected
launch diagnostic, which was interrupted and remains required.

| Candidate | Active rows | Candidate/control event cost |
| --- | --- | --- |
| Shared ordinary down | 2 / 3 / 4 / 5 | 0.7264 / 0.4899 / 0.6787 / 0.6407 |
| Shared ordinary SwiGLU | 2 / 3 / 4 / 5 | 0.7823 / 0.6956 / 0.8953 / 0.9077 |
| Vector draft FC against current C8 | 6 / 127 / 128 / 129 / 2048 | 9.3500 / 0.9087 / 0.9105 / 0.9093 / 0.3906 |

Shared operators use the actual ordinary-arithmetic token-row entry as control,
not five serial M1 launches. Seven alternating event groups retain raw samples.
Both shared families report zero local and static shared bytes. T1 SwiGLU is
slower at 1.0350, so the proposed model selector applies only inside explicit
canonical verification, never ordinary M1.

The FC vector passes all five exact dyadic shape checks but is over nine times
slower at six rows. Comparing only with the older R64 entry would hide this
regression. Any model dispatch must retain C8 for short shapes and independently
qualify larger shapes. No FC selector has been activated from these results.

These are synthetic CUDA operator observations, not end-to-end model speedups
or NInfer parity. Shared-down safety/model qualification and shared-SwiGLU model
integration are prepared, but the reboot interrupted the former before results.
Affected-stack safety, exact state/token application, quality, and paired request
cost remain required before promoting either candidate.
