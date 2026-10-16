# Prompt-attention tiled qualification

- Operator throughput: tiled/pipelined = 0.765–0.771x; outputs bit-identical.
- `ptxas`: tiled uses 255 registers and spills 4 B; baseline uses 236 registers and spills 0 B.
- Output identity: 5/5 cases bit-identical.
- Graph synccheck: 0 errors.
- Graph racecheck: rc=97, three hazards in tiled kernel.
- Standalone racecheck control A reports four hazards in the default pipelined kernel, in the same hazard classes. Control B timed out.
- Controls C/D were not run: memory preflight was 16.98 GiB, below the 50 GiB requirement.
- Neither kernel is proven race-free; observed hazards are not tiled-specific.
- Timing parity gate: prefill ON/OFF 0.97x at 8K; 0.91x at 32K with MTP=0 and MTP=4; full request 1.00x / 0.96x / 0.94x.
- The measured improvement supports an opt-in trial only. Decision: keep `MESH_SPECIALIZE_PROMPT_ATTENTION_TILED` default off; do not promote.

Carrack source: `/home/ndizazzo/dev/mesh/worktrees/p1-tiled-20261015.kEJo7f`.
Files over 500 KB and omitted raw/temporary inputs are inventoried in `raw-manifest.txt` where applicable.
