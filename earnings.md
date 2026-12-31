# Earn with micropayments in mesh-llm

Set a price for a model you serve, or pay another node for inference over
Bitcoin Lightning. Mesh reports token usage. The `pay-lightning` plugin handles
billing and settlement through a separate wallet plugin.

**Developer preview.** These examples use real funds. Start with small amounts.
The [v0.2.0 payment engine](https://github.com/Mesh-LLM/ln-payments-plugin/blob/v0.2.0/README.md)
requires Mesh with plugin payment support (0.79 or later).

![Mesh payments architecture](mesh/docs/assets/earnings-payments-architecture.png)

<p align="center"><em>mesh payments architecture</em></p>

## 1. Install payments plugins

Install the Lightning payment engine (`pay-lightning`) with one wallet plugin
on each node that buys or serves paid inference.

**Lexe** provisions a mainnet wallet when Mesh starts with a fresh profile.

For an existing Lexe wallet, follow the
[existing-wallet guidance](https://github.com/Mesh-LLM/lexe-wallet-plugin#state-and-safety)
before upgrading. Legacy `wallet-lexe` profiles require migration. Preserve your
wallet state and recovery seed.

```sh
mesh-llm plugins install Mesh-LLM/ln-payments-plugin@v0.2.0 Mesh-LLM/lexe-wallet-plugin
```

Lexe's default recovery seed location is
`<data_dir>/wallets/lexe-wallet/seedphrase.txt`, using `data_dir` from
`payment.json` (default `~/.mesh-llm/payments`). Back up this file securely and
keep it private.

**Nostr Wallet Connect (NWC)** connects to an existing mainnet wallet.

```sh
mesh-llm plugins install Mesh-LLM/ln-payments-plugin@v0.2.0 Mesh-LLM/nwc-wallet-plugin
```

Before starting Mesh, save the connection URI in a private file and set
`--uri-file` to its absolute path in the `nwc-wallet` plugin entry in
`~/.mesh-llm/config.toml`. See the [NWC configuration example](https://github.com/Mesh-LLM/nwc-wallet-plugin/blob/v0.1.0/README.md#configure).

Plugin control commands require a running node. If you already have a node
running, restart it after configuring the plugins. Use one node per set of
API and console ports.

## 2. Serve and earn

For a fresh provider, create `~/.mesh-llm/payments/payment.json` with an absolute
data directory and your model's exact advertised ID. For an existing profile,
preserve its directory and other settings.

```json
{
  "data_dir": "/absolute/path/to/payments",
  "prices": {
    "MODEL_ID": {
      "input_msat_per_million": 10000,
      "output_msat_per_million": 50000,
      "cache_discount_percent": 0
    }
  },
  "policy": {"mode": "free_only"}
}
```

The example sets rates of **10 sats per million input tokens** and **50 sats
per million output tokens**. One millisatoshi (`msat`) is one-thousandth of
a satoshi. Deposits and minimum payments also affect the total.

To serve on the public mesh, replace the model placeholder and start the node.

```sh
mesh-llm serve --auto --model 'MODEL_NAME_OR_HUGGING_FACE_REF'
```

Configure prices before startup so the node advertises paid service.
Keep the engine and wallet running. Receiving payments does not require enabling
automatic buying.

## 3. Consume paid inference

On a separate buyer machine, install the plugins and start a client. For
public discovery, run the following command.

```sh
mesh-llm client --auto
```

To target a specific mesh, use `mesh-llm client --join <token>` with the
provider's invitation instead. Public discovery can select a different mesh.
Run the remaining commands in a second terminal on the buyer machine.

### Find paid inference

On a running local node, look for `pay.ln.v1` in each model provider's
`requires[].channel` gossip. The same model can have free and paid providers.

```sh
curl -fsS 'http://127.0.0.1:9337/mesh/v1/models?limit=500' |
  jq '.data[] | .id as $model | .providers[]
      | select(any(.requires[]?; .channel == "pay.ln.v1"))
      | {model:$model, node:.provider_id, available}'
```

The example checks the first page. If the response has a `next_cursor`, use
it as the `cursor` parameter for the next page. Prices are negotiated separately.
The `available` field describes routing eligibility. Check the wallet balance
and spending policy separately.

### Fund a wallet and enable spending

If you need to fund your wallet, create a funding invoice. This example
requests 1,000 sats.

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"fund","amount_msat":1000000}'
```

Pay the returned BOLT11 invoice from another Lightning wallet, then check
the balance.

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"balance"}'
```

Funding alone leaves the spending policy unchanged. The following command
**authorizes automatic purchases** with a daily budget of 500 sats.

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"policy","value":{"mode":"automatic","daily_budget_msat":500000}}'
```

The [v0.2.0 engine](https://github.com/Mesh-LLM/ln-payments-plugin/blob/v0.2.0/crates/mesh-llm-pay-lightning/src/runtime.rs#L179-L201)
stores this policy in the ledger across restarts. The `policy` in
`payment.json` only sets the initial policy for a new ledger. Check the
active policy with the control command.

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"policy"}'
```

The daily budget applies across requests. The
[buyer's rate ceilings](https://github.com/Mesh-LLM/ln-payments-plugin/blob/v0.2.0/README.md#buy-inference)
can also prevent a purchase.

Use `free_only` to return to free inference:

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"policy","value":{"mode":"free_only"}}'
```

`free_only` stops new paid purchases; already-admitted work can still settle.

Check settled payments with:

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"transactions","limit":20}'
```

Controls use management port `3131`; add `--port PORT` if yours differs.

## How payments work

Peers agree on prices, and an initial admission payment counts toward the first
bill. Any unused portion of that initial deposit is not refunded.
Warm clients in good standing skip that payment. Backend-reported usage
determines the final bill, with any remainder invoiced asynchronously. Three
unpaid final invoices cause the provider to refuse further paid inference.

Initial admission payment and minimum payments are configurable as follows:

```sh
mesh-llm plugins call pay-lightning control --input '{"command":"min_payment","value_msat":1000}'
mesh-llm plugins call pay-lightning control --input '{"command":"admission_deposit","value_msat":5000}'
```

Buyers rely on provider usage reports for billing. Mesh also supports
experimental [inference receipts](mesh/docs/RECEIPTS.md) for checking model
execution. Receipts are off by default.
Revenue sharing across split-model workers is not yet supported.

See the [Lightning engine guide](https://github.com/Mesh-LLM/ln-payments-plugin)
for protocol and operator details.
