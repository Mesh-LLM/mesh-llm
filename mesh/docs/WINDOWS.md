# Windows and WSL2

## Native Windows with NVIDIA GPUs

Start with the [Windows installer](https://meshllm.cloud/docs/getting-started/installing-windows/).
Mesh supports CUDA on native x64 Windows, including RTX 50-series cards.
In a new PowerShell window, check which GPUs and runtimes Mesh sees.

```powershell
mesh-llm gpus
mesh-llm runtime list
```

If setup didn't install CUDA, run `mesh-llm runtime install cuda`. Mesh picks a
compatible runtime for your driver. If setup started the background service,
load a model into the running node instead of launching a second copy on the
same ports.

```powershell
mesh-llm load unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

To test a GGUF file directly with no running node, use an absolute path.

```powershell
mesh-llm serve --local-model-only --gguf "C:\models\model.gguf"
```

This [development mode](USAGE.md#serve-a-local-gguf-for-development) skips the
console and mesh networking. If a model seems to be missing, check
`%LOCALAPPDATA%\huggingface\hub`. Mesh and Python tools can use different caches.

## Linux runtimes in WSL2

Use the [Linux installer](https://meshllm.cloud/docs/getting-started/installing-linux/)
inside your distribution. For CUDA, install the NVIDIA driver on Windows.
If a runtime needs a missing library such as `libcudart.so.13`, follow
[NVIDIA's CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
to install the matching toolkit inside Linux. Keep the Windows driver in place.

### Connect to another machine on your LAN

On Windows 11 22H2 or later, [mirrored networking](https://learn.microsoft.com/en-us/windows/wsl/networking#mirrored-mode-networking)
lets WSL2 use the host's network interfaces and supports multicast. In
`%UserProfile%\.wslconfig`, add or update the setting under `[wsl2]`.

```ini
[wsl2]
networkingMode=mirrored
```

Save your work in all WSL sessions before running `wsl --shutdown` in
PowerShell. Reopen your distribution and follow the
[two-machine LAN guide](https://meshllm.cloud/docs/meshes/private-meshes/#connect-two-computers-on-one-local-network).

If the other machine can't connect, check the Windows and Hyper-V firewall
rules for mDNS (UDP 5353) and the peer's QUIC port. Use
[`--bind-ip` and `--bind-port`](MESHES.md#multi-interface-linux-and-docker-hosts)
to select a specific interface and UDP port. The HTTP API and console use
separate listeners. You can leave both on loopback for peer traffic.

If each machine has its own copy of the same GGUF, follow
[Split a pre-copied local GGUF across nodes](USAGE.md#split-a-pre-copied-local-gguf-across-nodes).
Use the same logical model name on both machines. The local paths can differ.
