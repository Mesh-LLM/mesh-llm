# Shared context for helpers (parity4 NInfer work), 2026-10-29
Repo (local, Mac): /Users/ndizazzo/dev/worktrees/ninfer-direct-runtime  (do NOT commit; parent commits. Do NOT touch the 18 staged files' index state; never run git add/commit/reset/stash.)
Carrack host: ssh carrack.patio51.com. RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025. Snapshot source tree mirroring local working tree: /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/head-equiv-integrated-20261026
Toolchain on Carrack: TC=$HOME/.rustup/toolchains/nightly-2026-09-25-x86_64-unknown-linux-gnu; export PATH="$TC/bin:$HOME/.cargo/bin:/opt/cuda/bin:$PATH" RUSTUP_TOOLCHAIN=nightly-2026-09-25
Cargo builds on Carrack MUST: use your OWN copy of the tree under /home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-<name>/ and your OWN CARGO_TARGET_DIR=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-<name>, and hold `flock /tmp/mesh-specialize-build.lock` around cargo (serial builds). Use `just with-lld cargo ...`.
GPU0 (RTX 5090) is OFF LIMITS: never run anything touching CUDA/GPU, never take /tmp/mesh-specialize-gpu0.lock. Write GPU scripts for the parent to queue instead.
Pinned NInfer source (read-only): /home/ndizazzo/dev/oss/ninfer-dev-2c94555b (head 2c94555b8a74c3feff25df8a50b767c22961e559)
Evidence root (read-only for helpers except your own new dir): /data/parity4-evidence-20261025
Knowledge dir: crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025 (read AGENTS.md in crates/mesh-specialize first).

Key facts:
- Default verify stack (MESH_SPECIALIZE_CANONICAL_TARGET=off) uses NInfer-port sliced-K MMA verify kernels: 17.96 ms/round BF16, 16.97 FP8 vs NInfer 16.54/16.30 (same prompt pg19-8k, MTP4). Phase split default BF16: verify 15.08, draft 2.04, teacher 0.83 ms/round.
- Default stack quality: BF16 512/4096/8192 PASS; FP8 512/4096 PASS (commit b61408894e); FP8 8192 running.
- Canonical exact stack: 21.97/21.61 ms/round. Qualification 193 pass; boundary/fp8/auto aborted by GPU Xid 13 "Illegal Instruction Parameter" at case 54 (32767 tokens, retained_fused, depth 1, FP8 KV, graphs auto) after cases 0..53 in the same process; isolated case passes 5x incl. memcheck. BF16 same shapes pass. Cases list: /data/parity4-evidence-20261025/qualification-integration-core-b-20261029/boundary-fp8-auto-cases.json
- The qualified bundle (xtask) was built from the WHOLE working tree. 18 files are staged (git diff --cached --name-only); ~40 more modified and ~55 untracked source files belong to the same inherited work.
- Notepad: /Users/ndizazzo/dev/worktrees/ninfer-direct-runtime/.omo/notes/ulw-ninfer-parity-20261029.md (read for history).
