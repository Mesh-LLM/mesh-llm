# Stage-3 local cleanup receipt

Date: 2026-10-24T10:31:18.965Z
Main branch head: 8bb52fb44e (lanes landed in 8bb52fb44).

Every lane patch is present in main (git patch-id --stable over 6ff61c633..branch vs main --no-merges).
Lane SHAs differ from main only because the integration history was reworded (message-only, trees identical).

## Worktrees removed

- /lanes/integ (stage3/integ): removed
- /lanes/r1-gate (stage3/r1-gate): removed
- /lanes/r2-attn (stage3/r2-attn): removed
- /lanes/r3-prep (stage3/r3-prep): removed
- /lanes/r4-gemm (stage3/r4-gemm): removed
- /lanes/r5-gdn (stage3/r5-gdn): removed
- /lanes/r6a-spill (stage3/r6a-spill): removed
- /lanes/r6a-verify-attn (stage3/r6a-verify-attn): removed
- /lanes/r6b-nvfp4-down (stage3/r6b-nvfp4-down): removed
- /lanes/r6c-gdn-verify (stage3/r6c-gdn-verify): removed
- /lanes/r6d-draft-attn (stage3/r6d-draft-attn): removed
- /lanes/r7-norms (stage3/r7-norms): removed

## Branches deleted (name, last SHA)

- stage3/integ 0d01e3fdec3fc965f70d2a5ebdd6f7655614c72a deleted
- stage3/integ-pre-reword e22a4e1477cf0025e4a8d3700db01d70f873960d deleted
- stage3/r1-gate cdf833492f1ef442b3dc5f978b009f760c85e579 deleted
- stage3/r2-attn 08c421283e575be0aa25e47391baf4c129162e19 deleted
- stage3/r3-prep 9d9709511927745dd615124fc09b1e0a326473d7 deleted
- stage3/r4-gemm f1946b37df0c8c711286a73b1aa5dbb0666700e6 deleted
- stage3/r5-gdn a6f04909fe8ddfe55413a03ec9eb3d09dffce5b1 deleted
- stage3/r6a-spill 0d01e3fdec3fc965f70d2a5ebdd6f7655614c72a deleted
- stage3/r6a-verify-attn 5de19a0a3f338c5a59afb6fcc4053d8308441348 deleted
- stage3/r6b-nvfp4-down c17a2eb8bb6f7e95c7217fb76b2d6c52f19d6f98 deleted
- stage3/r6c-gdn-verify 95711e530dab46f690a2e74a26045de2c2e4dd0d deleted
- stage3/r6d-draft-attn b7ce9e4d598fa3b7c6881abc7d892136fff29f88 deleted
- stage3/r7-norms a9ff0d80d92d84670b2c39e9647dab385b106137 deleted

## After

```
/Users/ndizazzo/dev/mesh/mesh-llm                                         5b7c9c83ed [main]
/Users/ndizazzo/dev/worktrees/2026-10-17/mesh-llm-pr-2472-review          6081df2769 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2457-review-d43b947  d43b947ac4 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2459-review          5a85a852da (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2485-review-056b8155 056b815565 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2488-review-f5bae5c  f5bae5c890 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2489-review          6f3ad96460 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2490-review          fbc480ad47 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2491-review-613370a  613370a00e (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2492-review-6df4dd6  6df4dd65fc (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2493-review-2657375  2657375852 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2494-review-87f4fb3c 87f4fb3c35 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2496-review-1a8d0d1  1a8d0d1977 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2497-review-27ad446  27ad446018 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2511-review          64f938ebac (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2512-review-01a159ba 9a61eb26f5 (detached HEAD)
/Users/ndizazzo/dev/worktrees/2026-10-20/mesh-llm-pr-2513-review          fd44534b10 (detached HEAD)
/Users/ndizazzo/dev/worktrees/mesh-llm-pr-2510-review-20261020            7ac68ea4a0 (detached HEAD)
/Users/ndizazzo/dev/worktrees/ninfer-direct-runtime                       8bb52fb44e [codex/issue-1393-feasibility]
/Users/ndizazzo/dev/worktrees/pr-2502-review-7ea8530f                     7ea8530f44 (detached HEAD)
(no stage3/* branches)
```
