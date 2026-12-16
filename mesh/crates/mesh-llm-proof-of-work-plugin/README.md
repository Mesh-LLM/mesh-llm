# mesh-llm-proof-of-work-plugin

A built-in [peer evidence](../mesh-llm-plugin/README.md#peer-evidence-verification) plugin. A node running it admits only providers that published a proof of work for their node ID: a nonce for which SHA-256 of a domain tag, the node ID and the nonce is below a target set in bits of work (default 42, in steps of 1/16). The node ID is part of the hash, so a proof cannot be copied to another node.

With `--mine`, it mines its own node's proof on the GPU, through CUDA on NVIDIA GPUs or Metal on macOS, saves it next to the node key and publishes it. Each driver is loaded at runtime and compiles the kernel in [`src/native/`](src/native), so neither building nor running needs a GPU toolchain. Each bit doubles the time: 42 bits take about 30 minutes on an Apple M3 Max.

`mesh-llm` runs it as a child process (`mesh-llm --plugin proof-of-work`) on nodes that join the public mesh. It mines on every node that is not a client. Such a node hides every provider that has not published a valid proof yet. An operator turns it off with:

```toml
[[plugin]]
name = "proof-of-work"
enabled = false
```

To raise the required work, for example when a mesh agrees on a higher value, set `bits` and restart. It is both what the node requires of providers and what it mines to, so every node in the mesh needs the new value. A node with a saved proof that already shows enough work publishes it again; otherwise it mines a new one. Setting `bits` alone does not turn the plugin on in a private mesh:

```toml
[[plugin]]
name = "proof-of-work"
settings = { bits = 44 }
```

It owns the proof format, the verifier, the miner and its GPU backends. It does not decide when it runs; `mesh-llm-host-runtime` does.
