# Verify attention MMA: unset selector is `auto` (FP8 KV startup regression fix), 2026-10-30

Regression: 88e269f4eb made `MESH_SPECIALIZE_VERIFY_ATTENTION_MMA` default `On`; `SplitAttention::new`
then ran the strict prerequisite check, so every FP8 KV run with the selector unset failed at
startup with "requires BF16 KV (found fp8)". The promotion evidence was BF16-only; found by the
MTP small-ops FP8 arm (`/data/parity4-evidence-20261025/mtpops2-20261030/ops-fp8-0-off.json`).

Fix: unset parses to `Mode::Auto`, which selects the MMA partial exactly when BF16 KV, the fine
verify schedule and qcache off all hold. Explicit `on` keeps the strict startup error; `off` is
unchanged. The split-decode guard in `stream_forward.rs` now rejects only explicit `on`.

GPU proof (`/data/parity4-evidence-20261025/autofix-20261030`, MTP4 pg19-8k, 256 outputs):

| Run | Result |
|---|---|
| HEAD 2094d80696, FP8, unset | fails at startup (reproduces the regression) |
| fixed, FP8, unset | completes, 89 rounds, MMA not selected, IDs == explicit `off` |
| fixed, FP8, explicit `on` | fails at startup (strict) |
| HEAD vs fixed, BF16, unset | both MMA, 85 rounds, identical IDs, 17.18 ms/round |

Host gates: cargo fmt --all --check; mesh-specialize lib tests 1833 passed (new
`auto_selects_only_where_prerequisites_hold_and_on_stays_strict`); clippy -D warnings.
