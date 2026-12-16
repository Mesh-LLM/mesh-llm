# mesh-llm-proof-of-work-plugin

A [peer evidence](../mesh-llm-plugin/README.md#peer-evidence-verification) plugin. A node running it admits only providers that published a proof of work for their node ID: a nonce for which SHA-256 of a domain tag, the node ID and the nonce is below a target set in bits of work (default 42, in steps of 1/16). The node ID is part of the hash, so a proof cannot be copied to another node.

With `--mine`, it mines its own node's proof on the GPU, through CUDA on NVIDIA GPUs or Metal on macOS, saves it next to the node key and publishes it. Each driver is loaded at runtime and compiles the kernel in [`src/native/`](src/native), so neither building nor running needs a GPU toolchain. Each bit doubles the time: 42 bits take about 30 minutes on an Apple M3 Max.

`run` serves it over the plugin protocol, given its flags.

It owns the proof format, the verifier, the miner and its GPU backends. It does not decide when it runs or with which flags.
