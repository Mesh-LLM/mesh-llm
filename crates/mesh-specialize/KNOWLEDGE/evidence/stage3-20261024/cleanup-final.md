# Stage-3 cleanup receipt (Carrack roots, NInfer dev worktree, local temp, services) - 2026-10-24

Lane worktrees and stage3/* branches were removed earlier; see `cleanup-local.md`.
Every run's evidence was packed into `packed/*.tar.xz` (sha256 sidecars, each under 1 MB, privacy grep clean)
before removal.

## Carrack: services and containers (closeout-carrack.sh, guarded on no chain PIDs and a free GPU0 lock)

```
closeout 2026-10-24T17:00:51-04:00
## services (expected inactive before and after)
ninfer-qwen38.service inactive
battlecity-comfy.service inactive
## containers before restore
ardour-mcp Up 25 hours (healthy)
comfyui-mcp Exited (143) 17 hours ago
buildx_buildkit_local0 Up 2 weeks
comfyui-mcp started
## containers after restore
ardour-mcp Up 25 hours (healthy)
comfyui-mcp Up 5 seconds (health: starting)
buildx_buildkit_local0 Up 2 weeks
## GPU0
935 MiB, 0 %
```

Restored to the prior state: `ninfer-qwen38` and `battlecity-comfy` were inactive before stage 3 and remain inactive.
`comfyui-mcp` was stopped on Nick's instruction ("Stop, restart after") and is started again. `ardour-mcp` and the
buildx builder were never touched.

## Carrack: run root and NInfer dev worktree

```
removal 2026-10-24T17:01:20-04:00
service build dir (must be untouched): /home/ndizazzo/dev/oss/ninfer/build 2026-10-21 15:56:15.414709670 -0400
ninfer dev head: 2c94555b8a74c3feff25df8a50b767c22961e559
sizes: 11G	/home/ndizazzo/dev/mesh/worktrees/stage3-20261024 2.4G	/home/ndizazzo/dev/oss/ninfer-dev-2c94555b 
worktree removed: /home/ndizazzo/dev/oss/ninfer-dev-2c94555b
worktrees after:
/home/ndizazzo/dev/oss/ninfer 64d10fbf [master]
root removed: /home/ndizazzo/dev/mesh/worktrees/stage3-20261024
exists after: root=no ninfer_dev=no
service build dir after: /home/ndizazzo/dev/oss/ninfer/build 2026-10-21 15:56:15.414709670 -0400
free space /home: /dev/nvme1n1p2  782G  629G  144G  82% /home
```

The service build `~/dev/oss/ninfer/build` (64d10fbf) is untouched: same mtime before and after. The dev worktree was
removed with `git worktree remove` and pruned. The Carrack scratch files in /tmp (probe scripts, smoke outputs) are
removed too.

## Local temp

Removed the session temp root and the run notes file (`1.7G	/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/ninfer-stage3.XXXXXX.uFnby2iiB1;  28K	/var/folders/5q/y9dmlwq11tqd74j_17t5p5ym0000gn/T/ulw-20261023-234418.XXXXXX.md.KOmPQQHrIL`). After: RT exists: no; NOTE exists: no.
