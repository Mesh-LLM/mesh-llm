# NVFP4 A16 down decode qualification

Carrack RTX 5090, 2026-10-16. Candidate selector:
`MESH_SPECIALIZE_NVFP4_DOWN_DECODE=off|a16-add`; default remains `off`.

- Operator ON/OFF ratios: 0.51-0.55; ptxas reports 47 registers, no spill.
- Memcheck, eager/graph synccheck, and graph racecheck completed clean.
- Teacher-forced decode NLL: OFF 2.603935, ON 2.610072, delta +0.006138;
  paired 95% CI [-0.015038, +0.027313]. Wiki-long offset 0 delta +0.067.
- Greedy divergence appears at tokens 28-72 on longer prompts.
- MTP0 decode improves +1.3-1.4% with paired-CI support; full request improves
  1.0-1.3%. MTP4 at 8192 is parity.
- Aggregate gate is FAIL only on 512-token prefill (+0.03%).

Decision: keep the candidate opt-in and default off pending a quality decision.
Detailed runs and small receipts are archived beside this file. Files over
500 KB are represented in `raw-manifest.txt` by SHA-256 and byte count, keeping
the checked-in archive under the 3 MB cap.
