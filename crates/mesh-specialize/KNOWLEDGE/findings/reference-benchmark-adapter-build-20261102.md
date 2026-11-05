# Fresh pinned reference benchmark adapter build

Status: isolated CPU build verified. The benchmark adapter has not yet produced
fresh GPU benchmark receipts. This is separate from the perplexity scorer and
does not establish quality or performance parity.

The parent ran `.omo/notes/reference-adapter-fresh-build.sh` against the
authenticated NInfer source/runtime build at
`2c94555b8a74c3feff25df8a50b767c22961e559`. It compiles the unchanged existing
reference-only adapter source and six existing CPU product sources, archives
three products, and links against authenticated existing runtime inputs. It
does not add C++ source, invoke nvcc or CMake, change either input build, or
modify the service runtime.

The perplexity-only build lacks `ninfer_product_config`,
`ninfer_product_prompt_input` and `ninfer_media_acquire` archives. Their six
compilation commands come from the authenticated compilation database. Every
compiler flag is retained, with explicit new output/source paths. Dependencies
are captured before compilation and checked after compilation. Link input order
and multiplicity are retained from the existing adapter recipe.

The first attempt failed before compilation because six GCC module-map files
were absent. The parent inspected all six preserved original maps: each contains
exactly `$root .` followed by a newline, with SHA256
`baaec4674bfe97b3557dc70c067ac956fc9343b2402e7d730ac6ba6338df3ea8`.
The successful derivative declares them as retained extra inputs, compares the
corresponding original/fresh product sources, and copies the maps only into its
new build tree. It does not attribute them to the fresh reference inventory or
remove module flags. The failed root is retained.

```text
source archive e7c0f3ac2dd3652f71c11925ca000e65d412083650815659002353840938b4c7
unchanged adapter source af2cf14c0f5729d13fe78a522db827aaf3a702860a71466666717942473c4383
new adapter 9c3857eb5479c7e9ddd418feffb8fa899c61d0180fbbfeaa0f525fcbc352a0be
adapter checksum receipt 604b4092183c964abf62768479053a1dd17f9ed0f11d06ff96188a2b2e1bcd82
build identity d7bf3cbbfe8a71fd97fb932d95d760e71974eee9d9d1788ccac796a35e84b193
evidence inventory d9291099d3351a45ff34dfcbdeb4cecee0a7920b4f692a9393c85f9e816368b0
```

The root is `tmp/ulw-resume-20261102.sg9xp3/reference-adapter-fresh-v2` under
the Carrack parity worktree. The parent verified all compile/archive/link and
postcheck/wrapper exits are 0, every adapter/evidence checksum, unchanged adapter
source bytes, six mapper origins, and resolved NInfer runtime libraries. The
original adapter and authenticated reference inventories remain unchanged.

This is fresh execution, not recovered historical build completion. Implicit
system/toolchain inputs are not hermetically attested. The final Rust benchmark
wrapper must still bind this adapter and its checksum receipt, matched options,
ordinary-target IDs, warmup/cache semantics and PID-bound memory observations.
No manifest or quality gate is marked passing by this build result.
