# Cleanup receipt, prefill lanes and re-match (2026-10-23)

## Local lane worktrees and branches (all content on main; P2b landed as identical cherry-pick 9f1b14e47)

removed lane=p1-attn tip=11689a395 dirty_files=0
removed lane=p2-small tip=ce1ef0d83 dirty_files=0
removed lane=p3-swiglu tip=f0263b328 dirty_files=0
removed lane=p2b tip=275d7f8a1 dirty_files=0
removed lane=integ tip=275d7f8a1 dirty_files=0
remaining prefill worktrees: 0
remaining prefill branches: 0

## Local temp root

`$TMPDIR/prefill-lanes.78hVDs43Ii` (2.5G: NInfer source copy, cargo targets, qualification
harness copies, pulled score directories) removed; exists=no.

## Carrack

Three orphaned watcher processes from local monitors killed by explicit PID (646204 container-guard loop,
730464/730617 phase tail). Roots removed:

```
646204 zsh -c while pgrep -f "/home/ndizazzo/dev/mesh/worktrees/prefill-lanes
730464 zsh -c tail -n 0 -F /home/ndizazzo/dev/mesh/worktrees/prefill-lanes-20
730617 tail -n 0 -F /home/ndizazzo/dev/mesh/worktrees/prefill-lanes-20261023/
orphans remaining: 0
live in rematch-20261023: 0
live in prefill-lanes-20261023: 0
live in prefill-p2b-20261023: 0
removed rematch-20261023 (1.9G) exists=no
removed prefill-lanes-20261023 (2.0G) exists=no
removed prefill-p2b-20261023 (1.8G) exists=no
/dev/nvme1n1p2  782G  619G  153G  81% /home
lock-free
inactive inactive 
0
```

Services `ninfer-qwen38.service` and `battlecity-comfy.service`: inactive before every run and inactive after
(as found). GPU0 idle, GPU lock free. Docker container `comfyui-mcp` was stopped at 15:24 with the user's approval
and left stopped as instructed (`batch/container-before.txt`, `batch/container-after.txt`).
