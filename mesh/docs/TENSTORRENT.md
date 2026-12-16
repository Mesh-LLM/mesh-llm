# Tenstorrent (Blackhole / Wormhole)

mesh-llm can run models on Tenstorrent accelerators through the `metalium` native
runtime: llama.cpp with the ggml Metalium backend (originally by
[marty1885](https://github.com/marty1885/llama.cpp/tree/metalium-support)). The runtime is
built by [Skippy](https://github.com/Mesh-LLM/skippy), which carries the backend in
`llama_cpp/patches/0098-ggml-add-the-Tenstorrent-Metalium-backend.patch`, with speed-ups and
fixes in `0099`–`0109`.

It has been tested on a Blackhole **p150a** with Qwen3-0.6B, 8B, 14B and 32B (Q8_0). Wormhole cards use the
same backend. No release bundle is published: build the runtime on the machine with the card.

## Requirements

- Linux x86_64 with a Tenstorrent card, its kernel driver (KMD) and firmware installed.
- A **tt-metal source checkout, built and installed into its own `build/` directory**. A
  tt-installer or Python wheel install does not have the headers and libraries the backend
  links against.
- The backend was written against tt-metal from early July 2026 (`96563e65b`). Much newer
  tt-metal may have changed APIs; keep a separate worktree at that commit if your main
  tt-metal is newer:

```bash
cd ~/tenstorrent/tt-metal
git fetch origin
git worktree add ../tt-metal-jul2026 96563e65b
cd ../tt-metal-jul2026
git submodule update --init --recursive
mkdir -p build && cd build
cmake .. -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_INSTALL_PREFIX=$(pwd) -DCMAKE_BUILD_TYPE=Release -G Ninja
ninja && ninja install
```

## Build the runtime and host

```bash
cd <path-to-your-mesh-llm-checkout>      # the tt-metal build above ends in its build/ directory
export TT_METAL_HOME=~/tenstorrent/tt-metal-jul2026
scripts/skippy-source.sh --ref pull/469     # see below
just runtime release metalium           # -> target/release/native-runtimes
just release-host-build                 # -> target/release/mesh-llm
```

No Skippy release publishes a `metalium` runtime, so it is always built from source.
`scripts/skippy-source.sh` points the build at a Skippy checkout or ref that has the
`metalium` backend, until the pinned release does (`scripts/skippy-source.sh --pinned` goes
back).

The runtime keeps `$TT_METAL_HOME/build/lib` (and `build/ttnn`, `build/tt_metal`) on its
library search path and remembers `TT_METAL_HOME` as the default `TT_METAL_RUNTIME_ROOT`,
so it keeps working without those variables at run time — as long as that tt-metal tree
stays where it was built.

## Run

```bash
./target/release/mesh-llm serve --llama-flavor metalium ...
```

The host finds the runtime in `native-runtimes/` beside it.

On a host with a Tenstorrent card (PCI vendor `0x1e52`) the `metalium` runtime is also picked
automatically ahead of CPU and Vulkan runtimes; `--llama-flavor metalium` makes it explicit.
Devices are named `METALIUM0`, `METALIUM1`, …

Only one process can use a card at a time. If another program holds it (for example a
Tenstorrent vLLM server), the runtime waits on tt-metal's `CHIP_IN_USE_0_PCIe` lock — stop
that program first.

## Tuning

| Variable | Default | Effect |
| --- | --- | --- |
| `GGML_METALIUM_MATH_FIDELITY` | `hifi2` | Matmul fidelity: `lofi`, `hifi2`, `hifi3`, `hifi4`. `lofi` is fastest. |
| `GGML_METALIUM_TRACE` | off | `1` records each repeated graph once and replays it. Roughly doubles decode speed; still marked unstable upstream. |
| `GGML_METALIUM_PRINT_REJECTED_OPS` | off | `1` prints every op the card declines (it runs on the CPU instead). |
| `GGML_METALIUM_DRAM_SHARDED_MATMUL` | `1` | Matmul weights are stored spread across the DRAM banks, which roughly doubles decode speed of large models. `0` keeps the plain layout. |
| `GGML_METALIUM_DRAM_SHARDED_MAX_N` / `_IN1_KB` | `24` / `768` | Tile and buffer sizes for those matmuls; the defaults were the fastest on a p150a. |
| `GGML_METALIUM_SDPA_DECODE` | `1` | Single-token attention uses tt-metal's flash-decode kernel. `0` uses the prompt kernel. |
| `GGML_METALIUM_FAST_KV_HEADS` | `1` | Splits the cached K/V into heads with one tile-level op. `0` uses the generic view path. |
| `GGML_METALIUM_RELEASE_ACTIVATIONS` | off | `1` frees each intermediate result right after its last use. Needed when the weights fill most of the card (see "Models bigger than the card"); costs nothing measurable on Qwen3-8B. |
| `GGML_METALIUM_TRACE_MAX_NODE_MB` | `16` | With trace on, graphs with a larger intermediate tensor (prompt steps of big models) run without a trace. `0` traces every graph. |
| `GGML_METALIUM_OP_TIMING` / `_HOST_TIMING` | off | Profiling: time per op (slow, disables trace), or host vs device time per step. Printed at exit. |

Measured on a p150a, Qwen3-0.6B Q8_0, `llama-bench -p 128 -n 32`, KV cache and flash
attention on the card:

| Setup | Prompt | Generation |
| --- | --- | --- |
| hifi4, no trace | ~440 t/s | ~16 t/s |
| lofi + trace | ~2,300 t/s | ~57 t/s |

Qwen3-8B Q8_0, lofi + trace (`llama-bench -p 512 -n 32 -d <context>`):

| Context already in the chat | Prompt | Generation |
| --- | --- | --- |
| empty | ~1,700 t/s | ~28 t/s |
| 4,096 tokens | ~1,800 t/s | ~21 t/s |

Through `mesh-llm serve` the same model generates at about 30 t/s.

Qwen3-14B Q8_0 (same settings): ~890 t/s prompt, ~16 t/s generation on an empty context and
~14 t/s with 4,096 tokens of context.

## Models bigger than the card

A model larger than the card's memory runs with some layers on the card and the rest on the
host CPU and RAM. Qwen3-32B Q8_0 (35 GB) on a p150a (34 GB) with 15 GB of host RAM serves with
this `config.toml`, plus `GGML_METALIUM_RELEASE_ACTIVATIONS=1` and `GGML_METALIUM_TRACE=1` in
the environment:

```toml
[defaults.hardware]
gpu_layers = 52          # of 64; the rest run on the CPU

[defaults.model_fit]
ctx_size = 8192
batch = 256
ubatch = 256

[defaults.model_fit.prefix_cache]
enabled = false          # see below

[gpu]
host_ram_offload = true  # count system RAM in the local fit
parallel = 1             # one KV cache of ctx_size, not four
```

```bash
./target/release/mesh-llm --llama-flavor metalium serve --local-model-only --config config.toml --gguf "$(pwd)/Qwen3-32B-Q8_0.gguf"
```

With this setup it generates at about 4.3 t/s and reads prompts at about 46 t/s; a 5,000-token
document takes a little over 3 minutes. `llama-bench` with 60 layers on the card (no KV reserve
for 8,192 tokens) reaches about 6 t/s. Perplexity is 4.43 on the same text where Qwen3-14B
scores 4.55 and Qwen3-8B 4.82.

- Every layer on the CPU costs generation speed, so keep `gpu_layers` as high as fits. The
  KV cache (`ctx_size` × `parallel`) and the prompt step (`ubatch`) share what the weights
  leave free.
- Keep the prefix cache off when the weights fill the card: with it on and 52 layers on the
  card, a 5,000-token prompt ran out of card memory.

## Limits

- One card per process (multi-card meshes are not wired up).
- Flash attention is on by default in this runtime; the upstream fork still gates it behind
  `GGML_METALIUM_EXPERIMENTAL_OPS=1`.
- Loading takes longer than with the plain layout (about 24 s instead of 13 s of weight
  upload for Qwen3-8B), because each weight is rearranged once on the way to the card.
- `llama-perplexity` with several sequences per batch (its default) fails on the card;
  pass `-b` equal to `-c` to run one sequence at a time.
- Weights are kept as BF16 / BFP8 / BFP4; the CPU-side precision of some quant types is not
  matched exactly.
- Flash attention needs Q, K and V head dims equal and a multiple of 32 (64/128 in most
  models). Other attention shapes, RoPE with offset dims, ALiBi and logit soft-capping fall
  back to the CPU.
- `test-backend-ops` still reports accuracy failures for some `MUL_MAT`, `CPY`, `RMS_NORM`,
  `ADD`/`MUL` cases on Blackhole, mostly batched shapes and rows that are not a multiple of 32
  wide; real models tested so far produce correct output.
