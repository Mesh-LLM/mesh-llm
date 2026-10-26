# Optional service snapshot qualification

The actual canonical edge launcher stopped before any row because Carrack no
longer has `battlecity-comfy.service`. `systemctl --user is-active` returned 4,
and `LoadState` was `not-found`. The launcher previously accepted only active
or inactive loaded units, so its cleanup repeated the probe failure and reported
a service/container postcheck error. The failed run and empty row ledger remain
at `restart2-canonical-edges`; they are not operator failures or passes.

The launcher now records `not-found` only when exit 4 is corroborated by an
actual `LoadState=not-found` query. Unexpected states and probe failures remain
fatal. Before/after service and container comparisons remain mandatory, and
ComfyUI must still be off. No service is started, stopped, disabled, or masked
by this qualification code.

Pure reducer tests cover active, inactive, verified absence, contradictory loaded
state, and failed probe exits. The full qualification contract suite, shell syntax,
and ShellCheck with explicit source resolution passed. The actual corrected
snapshot probe on Carrack also exited zero. The 28-row canonical edge rerun uses
a fresh `retry3-canonical-edges` evidence root; its model results remain pending.
