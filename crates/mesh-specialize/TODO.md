# NInfer engineering TODO

[PLAN.md](PLAN.md#active-ninfer-qualification-queue-2026-11-26) owns the
qualification jobs. This list tracks engineering follow-up for the internal
Qwen3.8 27B runtime at `4b7288a10`. Keep any changes out of the frozen
Carrack run.

- [ ] Order first-use FP8 tensor-map uploads before launches on the
  nonblocking forward stream. Test a fresh map on an idle stream, and
  measure first-use cost separately from map reuse. Source and CUDA
  documentation establish the missing ordering guarantee; no fault
  has been reproduced.
- [ ] Refuse legacy `.mspec` oracle calls that consume unsupported Q/gate
  or convolution weight order, or convert the raw layout at the loader
  boundary. Check a nonuniform fixture against an independent reference.
  The accepted native `.ninfer` loader already supplies canonical views.
- [ ] Bring the reviewed fast-default runner into the tracked validation
  source after the live 406 audit. The tracked runner still refuses fresh
  signed requests unless the old ordinary-exact marker is expected.
  Keep the four distinct validator bindings and recorded toolchain.
- [ ] Tighten the Rust parity gate's coverage check. Require NLL decode
  and verify groups separately and generation for both KV formats.
  Add negative cases for missing groups; the current frozen merge
  already requires all 68 keys.
- [ ] Skip prefix checkpoint capture when it exceeds the cache budget,
  and select the longest reusable prefix before refreshing recency.
  Test a prompt larger than the cache and an unaligned longest match
  with a shorter aligned entry.
- [ ] Reject invalid verify split caps and device pool overrides at
  startup. Keep unset defaults and explicit `off` controls. Test the
  paths that resolve the settings, not only the numeric parser.
- [ ] Attribute the remaining prefill and TTFT deficit to the current
  dispatch. At 8192 tokens, the exploratory paired run measured about
  3.5% lower prefill throughput and 30 ms higher TTFT. Profile matched
  prompt windows at short, 8K, and 32K lengths. Separate attention, FP8 and
  NVFP4 projections, and GDN work before changing a tile, fusion, or
  normalization path.
- [ ] Measure the remaining 9-11-row attention projection gap using the
  existing sliced-K opt-in. Its FP8 decode NLL checks for all three row
  counts are already recorded. Use the
  [remaining safety and timing checks](KNOWLEDGE/evidence/parity4-20261025/attention-sliced-qualification.md#pending-checks)
  before considering a default change.
- [ ] Diagnose the FP8 MTP4 request gap. The exploratory 8K comparison
  measured only 2-3% slower rounds versus NInfer but 9-12% slower requests.
  Compare acceptance and round cost on matching token inputs before tuning
  verify projections or changing the attention arithmetic.
- [ ] Measure the cost of cold model startup separately from request TTFT.
  Native import hashes the entire model twice to bracket canonical view
  hashing; native MTP resolves its parents between two more checks. Use
  bytes and time per pass to judge whether a shared scan is worth it.
  Preserve the model pin and mutation checks.
- [ ] Review repeated CPU admission work after the current 406 seals.
  The runner replays each domain at freeze and around the admission call,
  in addition to the call itself. Separate the fresh replay from unchanged
  input verification only if a reviewed replacement still detects
  changes to the signed artifacts, toolchain, and device identity.
- [ ] Qualify resident prefix retirement, extra draft graph and device
  acceptance modes, and cold-versus-reused suffix behavior where the
  current matrix does not cover them. Use the existing
  [queued retirement diagnostic](KNOWLEDGE/findings/queued-prefix-retirement-20261109.md)
  and [lifecycle checks](KNOWLEDGE/evidence/parity4-20261025/speculative-lifetime-admission.md).
  The scheduler, bounded prefix cache, and host sampling distribution
  already exist; the remaining work is native coverage and integration.

Keep schedule and arithmetic experiments separate. The unqualified FP16 V
round experiment needs its own exactness, quality, and timing decisions.
Isolate session zeroing, reuse, and FP8 SwiGLU Bulk if the paired data still
shows a gap they could explain. Don't restart rejected K64 draft FC, split-K
tail, or NVFP4 warp-specialized variants without new evidence.

Serving, paged context, and integration of non-greedy sampling are later
work. The current qualification covers the internal runtime and its
benchmark and diagnostic commands.
