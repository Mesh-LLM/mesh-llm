Default sanity was checked on commit d11905f88.
The console run exited 0. With the override unset, dispatch selected
nvfp4_a16_linear_add_decode_k17408 (selected_a16_add 56).
Explicit off selected nvfp4_quantize, nvfp4_decode_exact, and residual_add_bf16;
explicit a16-add selected the A16 kernel. A bogus value exited 1 with the
expected error: MESH_SPECIALIZE_NVFP4_DOWN_DECODE must be off or a16-add
(found "bogus").
Default and explicit a16-add produced identical output for pg19-512 off,
wiki-32k off, and pg19-512 mtp4 (256 tokens).
All 6 nvfp4_down_decode tests passed. Cleanup retained ninfer-qwen38 active;
health returned 200.
The xtask SHA-256 is 086f833a…; the PTX SHA-256 is 47f374d7… .
Carrack source: /home/ndizazzo/dev/mesh/worktrees/a16-down-default-20261016.kER4kq
Files omitted for size are listed with SHA-256 and byte counts in raw-manifest.txt.
