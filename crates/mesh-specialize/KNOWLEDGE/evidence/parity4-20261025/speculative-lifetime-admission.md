# Speculative lifecycle receipt admission

The queued real-weight/lifetime batch remains unchanged. Its saved request
reports will be replayed through `speculative-lifetime-admission.jq` and the
CPU-only `adjudicate-real-weight-clock-batch.sh`; no inference is repeated by
that adjudication step.

The predicate requires numeric nonnegative integer clocks, exact request and
accepted-output interval subtraction, positive ordered publication counts,
contiguous group ordinals, one terminal final group, a publication increment no
larger than depth plus one, and agreement between group endpoints and first/last
output timestamps. Fresh requests require reader
completion before actual owner release and return. Reused requests require
reader completion and intentionally null owner release. Missing or null
publication clocks cannot pass through jq's cross-type ordering rules.

Actual prompt vectors must match warmup, warmup and both measured requests must
share ordered process-origin clocks, depth/count/cursor/stop facts must match,
and repeated output IDs and acceptance decisions must agree. The batch replay
also checks actual KV/graph selection, fresh/reused equality, and identical
tool/PTX bindings. It does not invent a reader count or claim persistent pool
destruction from a timestamp.

The deterministic parser fixture passed for fresh and retained ownership, and
all ten malformed mutations were rejected: null publication, wrong ordinal,
early terminal, wrong interval, absent fresh release, reversed request order,
wrong prompt vector, changed acceptance, an oversized publication group and a
false retained-owner release. The initial parser did not bound per-group retained
increments; its two-group synthetic fixture also admitted a fifteen-output
increment at depth four. The fixture now uses valid bounded groups, and collapsing
them into an oversized terminal group is rejected.
Shell syntax and ShellCheck passed. These are admission tests, not CUDA
ownership or hardware evidence. Actual 16-configuration results remain pending,
as do EOS, extra token modes, draft graphs and final parity gates.
