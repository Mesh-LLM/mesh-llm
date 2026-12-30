<p align="center">
  <img src="mesh/docs/mesh-llm-wordmark.png" alt="Mesh LLM" width="300">
</p>

<p align="center">
  <strong>Run AI models across your machines with one OpenAI-compatible API.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="https://meshllm.cloud/docs/">Documentation</a> ·
  <a href="https://meshllm.cloud/catalog/">Model catalog</a> ·
  <a href="https://github.com/Mesh-LLM/mesh-llm/releases">Releases</a>
</p>

[![Mesh LLM console showing connected machines, available models, and GPU memory](mesh.png)](https://meshllm.cloud/docs/running-models/console-chat/)

## Quick start

**1. Install Mesh LLM.** To run in the foreground, decline the background
service if setup offers it.

macOS or Linux

```sh
curl -fsSL https://meshllm.cloud/install.sh | bash
```

Windows PowerShell

```powershell
irm https://meshllm.cloud/install.ps1 | iex
```

Follow any `PATH` instructions. If the installer skipped setup, run `mesh-llm setup --no-service`.

**2. Start a node.** This downloads and runs Qwen3 (0.6B) without joining a public mesh.

```sh
mesh-llm serve --model unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

**3. Try a prompt.** Keep the terminal open. In [the console](http://localhost:3131),
ask "How does a jellyfish swim?"

To connect an app, set its OpenAI base URL to `http://localhost:9337/v1` and
pick a [model ID](http://localhost:9337/v1/models).

## How it works

**Route requests by model.** [Add a second machine](mesh/docs/MESHES.md#create-an-unpublished-mesh-and-join-by-token)
without changing your app's API URL. Mesh routes requests to a node serving
the model you name. Send `"model": "mesh"` to let Mesh
[choose a model](https://meshllm.cloud/docs/capabilities/automatic-routing/).

![A client sends a request to Mesh, which routes Qwen to this machine or Gemma to a peer.](mesh/docs/assets/model-routing.svg)

**Split one model across machines.** When a supported model needs more GPU
memory than one machine has, [Skippy](https://github.com/Mesh-LLM/skippy)
runs its layers in stages. Each machine passes its output to the next.
The first machine streams the answer back to your app.

![One model split across three machines. Each runs its layers in order and the result returns to the first machine.](mesh/docs/assets/model-split.svg)

## Guides

| Task | Documentation |
| :--- | :--- |
| Set up a machine | [Installation](https://meshllm.cloud/docs/getting-started/installing-mesh/) · [Hardware support](https://meshllm.cloud/docs/running-models/hardware-support/) · [Windows and WSL2](mesh/docs/WINDOWS.md) |
| Connect machines | [Join by invite](mesh/docs/MESHES.md#create-an-unpublished-mesh-and-join-by-token) · [Restrict membership](mesh/docs/MESHES.md#ownership-and-admission-control) · [Public mesh](https://meshllm.cloud/docs/meshes/) |
| Run models | [Choose a model](https://meshllm.cloud/docs/running-models/) · [Split a large model](https://meshllm.cloud/docs/running-models/running-large-models/) · [Speech and embeddings](mesh/docs/USAGE.md#serve-chat-speech-and-embeddings-together) |
| Build an app | [OpenAI API](https://meshllm.cloud/docs/capabilities/) · [Coding agents](https://meshllm.cloud/docs/integrations/agents/) · [SDKs](https://meshllm.cloud/docs/sdks/) · [Plugins](https://meshllm.cloud/docs/plugins/) |
| Manage a node | [CLI](https://meshllm.cloud/docs/reference/cli/) · [Configuration](https://meshllm.cloud/docs/configuration/) · [Troubleshooting](https://meshllm.cloud/docs/help/troubleshooting/) · [Paid inference](earnings.md) |
| Contribute | [Architecture](https://meshllm.cloud/docs/architecture/) · [Build from source](CONTRIBUTING.md) · [Testing](mesh/docs/design/TESTING.md) · [Maintainers](MAINTAINERS.md) |

[Project documentation index](mesh/docs/README.md)

## Project sponsors

Mesh LLM is free and open source, thanks to the hard work of contributors and sponsors.

Thank you to [Spiral](https://spiral.xyz), [General Inference](https://generalinference.xyz),
and [Depot](https://depot.dev) for backing the project.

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
    <td align="center" valign="middle" width="280" height="120">
      <a href="https://depot.dev">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://depot.dev/assets/brand/1693758816/depot-logo-horizontal-on-dark.svg">
          <source media="(prefers-color-scheme: light)" srcset="https://depot.dev/assets/brand/1693758816/depot-logo-horizontal-on-light.svg">
          <img alt="Depot" src="https://depot.dev/assets/brand/1693758816/depot-logo-horizontal-on-light.svg" width="128">
        </picture>
      </a>
    </td>
  </tr>
</table>

Our CI policy allows trusted jobs on `main` to use [Depot's managed GitHub Actions
runners](https://depot.dev/docs/github-actions/overview). Pull request checks run
on GitHub-hosted runners. Hardware-qualified GPU tests run on dedicated runners.
