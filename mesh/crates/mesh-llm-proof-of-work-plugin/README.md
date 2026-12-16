# mesh-llm-proof-of-work-plugin

A [peer evidence](../mesh-llm-plugin/README.md#peer-evidence-verification) plugin. A node running it admits only providers that published a proof of work for their node ID: a nonce for which SHA-256 of a domain tag, the node ID and the nonce is below a target set in bits of work (default 42, in steps of 1/16). The node ID is part of the hash, so a proof cannot be copied to another node.

With `--mine`, it mines its own node's proof on one CPU thread, saves it next to the node key and publishes it. Each bit doubles the time, so CPU mining suits tests and small `--bits`.

`run` serves it over the plugin protocol, given its flags.

It owns the proof format, the verifier and the miner. It does not decide when it runs or with which flags.
