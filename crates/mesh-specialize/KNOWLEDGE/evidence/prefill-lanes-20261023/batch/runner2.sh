#!/usr/bin/env bash
R=/home/ndizazzo/dev/mesh/worktrees/prefill-lanes-20261023
exec >>"$R/runner.console.log" 2>&1
printf 'RUN2 start %s\n' "$(date --iso-8601=seconds)"
rc=0; bash "$R/chain.sh" "$R" || rc=$?
printf 'RUN2 chain rc=%s\n' "$rc"
printf 'RUN2_EXIT %s\n' "$(date --iso-8601=seconds)"
