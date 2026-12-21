<p align="center">
  <img src="mesh/docs/mesh-llm-wordmark.png" alt="Mesh LLM" width="420">
</p>

![Mesh LLM web console](mesh.png)

Mesh LLM pools GPUs and memory across machines and exposes the result as one
OpenAI-compatible API at `http://localhost:9337/v1`. Start one node, add more
nodes later, and let the mesh decide whether a model runs locally, routes to a
peer, or uses Skippy stage splits for models that are too large for one box.

## Mesh and Skippy

[Skippy](https://github.com/Mesh-LLM/skippy/blob/main/README.md) owns model management, native inference, split
execution and OpenAI serving. It lives in its own repository,
[Mesh-LLM/skippy](https://github.com/Mesh-LLM/skippy). [Mesh](mesh/README.md)
adds peer discovery, transport, routing, plugins and the console around the
same Skippy serving implementation.

This repository holds Mesh only: the host, console, website and SDKs. It
tracks the Skippy crates on Skippy's `main` branch, with the resolved commit
pinned in the root `Cargo.toml` and `Cargo.lock`, and loads Skippy's native
runtime at run time instead of linking it.

Bare `just` (or `just build`) builds everything needed to run a model: it
builds the native runtime from source at the Skippy commit pinned in
`Cargo.lock` (or downloads a published release runtime when that commit is a
release), then builds the MeshLLM host and console. Another runtime can be
supplied with `--runtime-bundle`. See
[Skippy configuration](https://github.com/Mesh-LLM/skippy/blob/main/docs/CONFIGURATION.md)
and [split serving](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md).

## Quick start

Install the latest release executable:

```bash
curl -fsSL https://meshllm.cloud/install.sh | bash
```

On Windows, use PowerShell:

```powershell
irm https://meshllm.cloud/install.ps1 | iex
```

Install the Apple Silicon Homebrew formula with
`brew install Mesh-LLM/tap/mesh-llm`. Versioned formulas, Ubuntu and Arch
packages, checksums, SBOMs, and OCI images are produced by the public
[`Mesh-LLM/mesh-packaging`](https://github.com/Mesh-LLM/mesh-packaging)
repository. See the [platform install guides](https://meshllm.cloud/docs/getting-started/installing-mesh/)
for the supported package matrix and install commands.

Finish setup:

```bash
mesh-llm setup
```

On Windows PowerShell, use `mesh-llm.exe setup`. *(For native Windows notes, and for the optional WSL2 setup and multi-node LAN clustering, see the [Windows & WSL2 Troubleshooting Guide](#-windows--wsl2-troubleshooting).)*

To remove an executable install later, preview the cleanup first:

```bash
mesh-llm uninstall --dry-run
mesh-llm uninstall --yes
```

Uninstall preserves `~/.mesh-llm` configuration and identity data unless you
explicitly pass `--purge-config`.

Join the public mesh and start serving:

```bash
mesh-llm serve --auto
```

That command chooses a backend flavor, downloads a suitable model if needed,
joins the best discovered public mesh, starts the local API on port `9337`, and
starts the web console on port `3131`.

Check available models:

```bash
curl -s http://localhost:9337/v1/models | jq '.data[].id'
```

Send an OpenAI-compatible request:

```bash
curl http://localhost:9337/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GLM-4.7-Flash-Q4_K_M","messages":[{"role":"user","content":"hello"}]}'
```

For server deployments, add `--headless` to hide the web UI while keeping the
management API on the `--console` port:

```bash
mesh-llm serve --auto --headless
```

## Pick the workflow you need

| Goal | Command | Full guide |
|---|---|---|
| Try the public mesh | `mesh-llm serve --auto` | [docs/MESHES.md](mesh/docs/MESHES.md) |
| Start an unpublished mesh | `mesh-llm serve --model Qwen3-8B-Q4_K_M` | [docs/MESHES.md](mesh/docs/MESHES.md) |
| Serve one model without mesh networking (debugging/dev) | `mesh-llm serve --local-model-only --gguf /models/model.gguf` | OpenAI API defaults to `127.0.0.1:9337` (`--port` and `--listen-all` change it) |
| Publish your own mesh | `mesh-llm serve --model Qwen3-8B-Q4_K_M --publish` | [docs/MESHES.md](mesh/docs/MESHES.md) |
| Join by invite token | `mesh-llm serve --join <token>` | [docs/MESHES.md](mesh/docs/MESHES.md) |
| Run an API-only client | `mesh-llm client --auto` | [docs/MESHES.md](mesh/docs/MESHES.md) |
| Run a big model with splits | `mesh-llm serve --model hf://meshllm/<repo>@<rev> --split` | [docs/SKIPPY_SPLITS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md) |
| Run DeepSeek V4 and other ds4 models with DwarfStar | `mesh-llm plugins install Mesh-LLM/ds4-plugin` | [Setup and configuration](mesh/docs/plugins/dwarfstar.md) |
| Attach a Flash-MoE SSD backend | `mesh-llm serve` with `[[plugin]] name = "flash-moe"` | [docs/plugins/flash-moe.md](mesh/docs/plugins/flash-moe.md) |
| Automatically select a compatible model | `curl ... -d '{"model":"mesh", ...}'` | [docs/plugins/virtual-models.md](mesh/docs/plugins/virtual-models.md) |
| Use Goose, OpenCode, Claude Code, or Pi | `mesh-llm goose`, `mesh-llm opencode`, `mesh-llm claude`, `mesh-llm pi` | [docs/AGENTS.md](mesh/docs/AGENTS.md) |
| Earn by serving paid inference | `mesh-llm plugins install Mesh-LLM/ln-payments-plugin Mesh-LLM/lexe-wallet-plugin` | [earnings.md](earnings.md) |
| Build or contribute | `just build` | [CONTRIBUTING.md](CONTRIBUTING.md) |

## AI-generated contributions

> ⚠️ **Warning:** Using Claude (Anthropic) to write contributions for this
> repository may be against project policy — MeshLLM is LLM research
> infrastructure, and [Anthropic itself restricts Claude's use for LLM
> research](https://www.anthropic.com/news/expanding-safeguards-ai-research).
> If you use Claude for any part of a contribution, please flag it in your
> pull request description so maintainers can review it accordingly;
> unflagged Claude-written changes may put the contributing account in
> trouble with project policy.

## How the mesh works

- **Single-machine fit first.** If one node can host the full model, it serves
  the model locally without stage traffic.
- **Mesh routing.** Every node exposes the same `/v1` API. Requests are routed
  by the `model` field to the peer that can serve that model.
- **Encrypted peer transport.** QUIC end-to-end encrypts traffic between Mesh
  nodes, including inference requests, responses, and split-model activations.
  Iroh relays forward encrypted packets without reading their payload.
- **Owner-control plane.** Operator config and inventory actions use an
  additive `mesh-llm-control/2` lane with explicit endpoint bootstrap, while
  public mesh join, gossip, routing, and inference stay on the public mesh
  plane for mixed-version compatibility.
- **Skippy stage splits.** Large dense models can load as package-backed layer
  stages. The coordinator plans contiguous layer ranges, starts downstream
  stages first, waits for readiness, then publishes the stage-0 route.
- **Layer packages.** Package repositories contain `model-package.json` plus
  GGUF fragments so peers fetch only the pieces needed for their assigned stage.
- **Public discovery.** Published meshes advertise through Nostr discovery;
  join tokens locate published or unpublished meshes. [Private membership requires
  admission control](mesh/docs/MESHES.md#ownership-and-admission-control).

For a deeper operator guide, see [docs/USAGE.md](mesh/docs/USAGE.md). For every CLI
command and switch, see [docs/CLI.md](mesh/docs/CLI.md).

### Local model-only serving

> **Debugging and development endpoint.** `--local-model-only` wires the OpenAI
> frontend directly to one local Skippy instance and bypasses mesh networking
> entirely. The supported path for OpenAI clients in production — including tool
> calls — is the regular mesh inference port, which includes the host-runtime
> normalizer. Use `--local-model-only` when you want a lightweight single-process
> setup without joining a mesh, not as a drop-in for the full serving path.

Use the direct topology when a process should expose one complete local model
through the OpenAI API without becoming a mesh node:

```bash
mesh-llm serve \
  --local-model-only \
  --gguf /models/model.gguf \
  --port 9337
```

Use `--gguf <absolute-path>` to serve a specific GGUF file directly. `--model
<absolute-path>` also works. Note that `--model <catalog-name>` does **not** work
here — catalog and HF-ref resolution is a mesh function and is not available in
the direct topology; the resulting error is not obvious. See the path requirements
below.

This mode starts the OpenAI frontend and one local Skippy model runtime. It does
not start QUIC, discovery, peer maintenance, split planning, plugins, release
lookup, the web console, or the management API. Add `--listen-all` only when the
OpenAI endpoint must bind beyond loopback. Startup fails if the complete model
does not fit within detected local capacity (or `--max-vram`); it never falls
back to distributed serving.

Values passed to `--model`, `--gguf`, and `--mmproj` must be absolute paths and
must not be symlinks. If you downloaded a model through
Hugging Face, resolve the cache symlink before passing the path:
`realpath <path-from-hf-cache>`.

## Automatic model selection (`model: "mesh"`)

Send `model: "mesh"` (or the compatibility alias `auto`) to select one
capability-compatible model. Streaming and non-streaming requests both use
core single-model routing by default. The Mixture-of-Agents committee ships
as the external plugin
[Mesh-LLM/moa-plugin](https://github.com/Mesh-LLM/moa-plugin): install it
with `mesh-llm plugins install Mesh-LLM/moa-plugin` (the `mesh-moa` short
name resolves once the plugin catalog lists it) and the installed copy
starts with the host. A `[[plugin]]` entry named `mesh-moa` in
`~/.mesh-llm/config.toml` is an override — `enabled = false` in it keeps
the installed copy from starting. Once installed, non-streaming text chat
to `mesh` is answered by the committee instead
(see [docs/design/MOA_GATEWAY.md](mesh/docs/design/MOA_GATEWAY.md)). Any
installed virtual-model plugin can override `mesh` the same way.

## Supported model families

MeshLLM runs models on [Skippy](https://github.com/Mesh-LLM/skippy), its
inference engine. Skippy tracks llama.cpp family parity with reviewed GGUF
representatives. The reviewed support set covers 72 P0/P1 family rows, with 89
certified rows in the full parity inventory, including Qwen, Llama, Gemma,
Mistral, DeepSeek, GLM, MiniMax, Phi, Granite, Hunyuan, EXAONE, Cohere, Falcon,
RWKV, and many others.

Split multimodal serving is certified for Qwen2-VL, Qwen3-VL,
Qwen3-VL-MoE, HunyuanOCR/Hunyuan-VL, and DeepSeek-OCR using real GGUF plus
projector fixtures. DeepSeek3 and EXAONE-MoE use package-backed stages because
the full GGUFs are too large for the cheap local baseline.

These counts were current when Skippy moved to its own repository. For the
up-to-date list, see Skippy's [FAMILY_STATUS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/FAMILY_STATUS.md): the
full artifact, split, wire dtype, cache policy, and exception matrix. See
[LLAMA_PARITY.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/LLAMA_PARITY.md) for the remaining llama.cpp parity
queue.

### Serve LLMs, Whisper, and ONNX models

Use `--model` for a GGUF model, a native whisper.cpp model file, or an ONNX
bundle. The examples below use the same Mesh HTTP listener.

```bash
curl -fL https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-tiny.bin -o ggml-tiny.bin

mesh-llm serve \
  --model Qwen/Qwen3-0.6B-GGUF@23749fefcc72300e3a2ad315e1317431b06b590a:Q8_0 \
  --model "$PWD/ggml-tiny.bin" \
  --model Xenova/all-MiniLM-L6-v2@751bff37182d3f1213fa05d7196b954e230abad9:onnx
```

Skippy selects the ANE policy for ONNX on supported Apple silicon and uses CPU
when the Core ML provider is unavailable. Use a complete model directory or
its primary graph for a local ONNX bundle. These models run whole on a serving
node. Other Mesh nodes can route task requests to it.

```bash
curl -fsS http://127.0.0.1:9337/skippy/v1/models | jq '.data[] | {id, task}'
```

Use the returned IDs with `POST /v1/chat/completions`,
`POST /v1/audio/transcriptions`, or `POST /v1/embeddings`. The Skippy listing
includes ready task models. OpenAI and Anthropic model discovery lists
available LLMs.

The same listener exposes `/skippy/v1/documents/ocr` and the
`/skippy/v1/images/similarity`, `/skippy/v1/images/depth`, and
`/skippy/v1/images/classify` routes when the corresponding ONNX models are
loaded. [Skippy task model examples](https://github.com/Mesh-LLM/skippy/blob/004cbf758946916888969a7b29fe263beed1372e/docs-site/content/running-models/onnx.mdx).

## Install and build notes

Tagged releases package one MeshLLM host payload per platform for Apple Silicon,
Linux x86_64 and ARM64, and Windows x86_64 and ARM64. The macOS archive includes Metal. The
Linux and Windows archives include a CPU runtime built from the pinned Skippy
commit. The host can also install compatible published runtimes from Skippy.
CUDA is available for Linux x86_64 and ARM64 and Windows x86_64. ROCm and
Vulkan are available for Linux and Windows x86_64.

The Windows ARM64 archive is `mesh-llm-aarch64-pc-windows-msvc.zip`.
The Linux ARM64 archive is `mesh-llm-aarch64-unknown-linux-gnu.tar.gz`.
Portable archives work offline with their bundled runtime in
`native-runtimes/<runtime-id>`.

Build from source with `just`:

```bash
git clone https://github.com/Mesh-LLM/mesh-llm
cd mesh-llm
just build
```

Source builds require `just`, `cmake`, Rust, `sccache`, the platform fast linker
(`mold` on Linux and lld on macOS/Windows), and Node.js 24 + npm. Cargo uses
these defaults from the checked-in configuration, including plain `cargo
build`. See [CONTRIBUTING.md](CONTRIBUTING.md) for installation commands and
linker fallback behavior. To exercise the release boundary locally, build the
neutral host and point it at a Skippy runtime bundle built from the pinned
Skippy commit or from the Skippy repository:

```bash
just release-host-build
MESH_LLM_NATIVE_RUNTIME_BUNDLE_DIR=/path/to/skippy/native-runtimes \
MESH_LLM_NATIVE_RUNTIME_CACHE_DIR="$(mktemp -d)" \
  ./target/release/mesh-llm runtime list
```

Runtimes are built in the Skippy repository. See
[docs/design/NATIVE_RUNTIMES.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/design/NATIVE_RUNTIMES.md) for the
manifest, discovery, and compatibility contract.

The shipped `mesh-llm` executable uses embedded release attestation for
provenance and admission hardening only. It does not apply to SDK, XCFramework,
or other native artifacts, and it is not a runtime integrity proof. Verify a
stamped packaged executable with `cargo run -p mesh-llm-release-attestation -- inspect --binary <path-to-packaged-mesh-llm> --public-key-file <release-signing-public-key.json>`.
A packaged release binary reports `valid`, an unstamped local or dev build
reports `missing`, and a binary that changed after packaging reports `invalid`.
Bare `inspect --binary ...` is only enough to classify an unstamped binary as
`missing`; stamped binaries require `--public-key-file` and otherwise report
`invalid` with an explicit error. Post-download mutation can flip a stamped
binary to `invalid`, but default startup still allows it.

## 🪟 Windows & WSL2 Troubleshooting

### Running natively on Windows (NVIDIA)

Native Windows CUDA works, including on CUDA 13.x drivers: GPU detection (`mesh-llm gpus`) and full-speed CUDA inference have been verified on driver 610.74 (CUDA UMD 13.3) with an RTX 4070 Ti. The earlier advice to switch to WSL2 when `mesh-llm` reported `0 GPUs` on CUDA 13 drivers predates the cuda12-runtime compatibility fix ([#1127](https://github.com/Mesh-LLM/mesh-llm/issues/1127)) and no longer applies to current releases.

The stable release works natively: the installer puts the product bundle and its CPU runtime in place, then add the CUDA runtime for your release and serve. No prerelease is needed, and no manual `PATH` edit for the runtime's DLLs:

```powershell
irm https://meshllm.cloud/install.ps1 | iex
mesh-llm runtime install cuda
mesh-llm serve --local-model-only --model "C:\path\to\model.gguf"
```

Good to know on native Windows:

- RTX 50-series and other Blackwell (SM 120) cards aren't covered by the stable release on native Windows yet: its only Windows CUDA runtime is CUDA 12, built for architectures up to SM 90, so `mesh-llm runtime install cuda` finds no compatible runtime for them. Use [WSL2](#running-under-wsl2-alternative) with the Linux CUDA 13 runtime until a Windows CUDA 13 runtime ships.
- `--local-model-only` requires an absolute path to a local `.gguf` file; catalog and Hugging Face refs are rejected in this mode.
- Models download to `%LOCALAPPDATA%\huggingface\hub` (the Rust `hf-hub` convention) — a separate cache from the Python tools' `~\.cache\huggingface`.
- `mesh-llm.exe` is not code-signed yet, so SmartScreen may prompt when launching it manually.

### Running under WSL2 (alternative)

WSL2 remains a solid alternative if you prefer the Linux CUDA runtimes or want the multi-node LAN setups described below.

#### 1. Install CUDA 13.0 Toolkit inside WSL2
Inside your Ubuntu WSL2 terminal, install `cuda-toolkit-13-0` to supply `libcudart.so.13`:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/13.0.0/local_installers/cuda-repo-wsl-ubuntu-13-0-local_13.0.0-1_amd64.deb
sudo dpkg -i cuda-repo-wsl-ubuntu-13-0-local_13.0.0-1_amd64.deb
sudo cp /var/cuda-repo-wsl-ubuntu-13-0-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update && sudo apt-get -y install cuda-toolkit-13-0

echo 'export LD_LIBRARY_PATH=/usr/local/cuda-13.0/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

#### 2. Enable Hyper-V & Windows Firewall for WSL2 Mirrored Mode
If you use WSL2 `networkingMode=mirrored` in `%UserProfile%\.wslconfig`, Windows 11 manages a separate **Hyper-V VM Firewall** that defaults to `Block` for inbound network traffic when third-party security software (e.g. Norton, McAfee) is present. 

##### 2.1 Configure Mirrored Networking (`.wslconfig`) Part 1
Create or edit `C:\Users\<username>\.wslconfig` on the Windows host:

```powershell
notepad $env:USERPROFILE\.wslconfig
```

##### 2.2 Configure Mirrored Networking (`.wslconfig`) Part 2

```ini
[wsl2]
networkingMode=mirrored
autoProxy=true
```

##### 2.3 Restart WSL in Powershell

Restart WSL in PowerShell:
```powershell
wsl --shutdown
```

##### 2.4 Enable Windows Firewall Needs

To allow incoming LAN connections to the Web UI (`3131`) and P2P QUIC mesh transport (`9337`), run **PowerShell as Administrator** on the Windows host:

```powershell
# 1. Allow Inbound Traffic through the WSL Hyper-V VM Firewall Container
$vmCreatorId = '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}'
Set-NetFirewallHyperVVMSetting -Name $vmCreatorId -DefaultInboundAction Allow

# 2. Allow MeshLLM Ports in Windows Defender Firewall
New-NetFirewallRule -DisplayName "MeshLLM TCP In" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 3131,9337 -Profile Any
New-NetFirewallRule -DisplayName "MeshLLM UDP In" -Direction Inbound -Action Allow -Protocol UDP -LocalPort 9337,5353 -Profile Any
```

#### 3. Match Model Paths for Direct LAN Reading
To ensure worker nodes load GGUF model shards directly off local NVMe/SSD storage without streaming tens of gigabytes over the network, ensure the `--gguf` file path string is identical across all nodes (or use symlinks/bind mounts):

```bash
# Example: Mount or symlink model path on worker nodes
sudo mkdir -p /mnt/d/models/
sudo mount --bind /path/to/local/fast/nvme/ /mnt/d/models/

# Launch Master and Worker with matching path strings
mesh-llm --llama-flavor cuda serve \
  --console 3131 \
  --gguf "/mnt/d/models/model.gguf" \
  --mesh-name "MainMesh" \
  --listen-all \
  --auto
```

## Documentation hub

| Doc | Use it for |
|---|---|
| [docs/MESHES.md](mesh/docs/MESHES.md) | Private meshes, public discovery, publishing, invite tokens, API-only clients |
| [docs/SKIPPY_SPLITS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/SKIPPY_SPLITS.md) | Running big models with package-backed Skippy stage splits |
| [docs/LAYER_PACKAGE_REPOS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/LAYER_PACKAGE_REPOS.md) | Contributing and publishing layer package repositories |
| [docs/AGENTS.md](mesh/docs/AGENTS.md) | Goose, Claude Code, OpenCode, Pi, curl, and blackboard |
| [docs/EXO_COMPARISON.md](mesh/docs/EXO_COMPARISON.md) | Balanced comparison with Exo |
| [docs/CLI.md](mesh/docs/CLI.md) | Command reference and JSON automation |
| [docs/USAGE.md](mesh/docs/USAGE.md) | Longer operational usage guide, runtime control, owner-control operator flows |
| [docs/design/TESTING.md](mesh/docs/design/TESTING.md) | Testing playbook, mixed-version QA, remote deploy checks |
| [docs/plugins/flash-moe.md](mesh/docs/plugins/flash-moe.md) | Optional Flash-MoE SSD expert streaming backend setup |
| [docs/plugins/dwarfstar.md](mesh/docs/plugins/dwarfstar.md) | DwarfStar (ds4) alternative engine setup on Apple Silicon |
| [docs/skippy/FAMILY_STATUS.md](https://github.com/Mesh-LLM/skippy/blob/main/docs/FAMILY_STATUS.md) | Certified Skippy model-family status |
| [docs/specs/mesh-setup-installer.md](mesh/docs/specs/mesh-setup-installer.md) | Installer/bootstrap and setup command behavior spec |

## CI infrastructure

<a href="https://depot.dev">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://depot.dev/assets/brand/1693758816/depot-logo-horizontal-on-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://depot.dev/assets/brand/1693758816/depot-logo-horizontal-on-light.svg">
    <img alt="Depot" src="https://depot.dev/assets/brand/1693758816/depot-logo-horizontal-on-light.svg" width="128">
  </picture>
</a>

Trusted `main` Linux jobs may use [Depot's managed GitHub Actions
runners](https://depot.dev/docs/github-actions/overview) through the checked-in
runner policy. Pull requests remain on GitHub-hosted runners. Hardware-qualified GPU tests remain on dedicated runners.

## Community

See [MAINTAINERS.md](MAINTAINERS.md) for the Mesh maintainers
and [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.

## Project sponsors

Mesh LLM is free and open source, thanks to the hard work of contributors and sponsors.

Thank you to [Spiral](https://spiral.xyz) and [General Inference](https://generalinference.xyz)
for backing the project.

<table>
  <tr>
    <td align="center" valign="middle" width="280" height="120">
      <a href="https://spiral.xyz">
        <img alt="Spiral" src="mesh/docs/sponsors/spiral-logo.svg" height="72">
      </a>
    </td>
    <td align="center" valign="middle" width="280" height="120">
      <a href="https://generalinference.xyz/#gh-light-mode-only"><img alt="General Inference" src="mesh/docs/sponsors/general-inference-logo.svg" height="32"></a>
      <a href="https://generalinference.xyz/#gh-dark-mode-only"><img alt="General Inference" src="mesh/docs/sponsors/general-inference-logo-white.svg" height="32"></a>
    </td>
  </tr>
</table>
