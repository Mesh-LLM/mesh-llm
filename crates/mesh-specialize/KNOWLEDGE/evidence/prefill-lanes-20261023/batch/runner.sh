#!/usr/bin/env bash
R=/home/ndizazzo/dev/mesh/worktrees/prefill-lanes-20261023
exec >>"$R/runner.console.log" 2>&1
printf 'RUN start %s\n' "$(date --iso-8601=seconds)"
rc=0; TEST_FILTERS="kv_fp8_prompt_mma prefill_small fp8_swiglu" bash "$R/build.sh" "$R" || rc=$?
printf 'RUN build rc=%s exit=%s\n' "$rc" "$(cat "$R/build.exit" 2>/dev/null)"
[ -x "$R/bundle/xtask" ] && [ "$(cat "$R/build.exit")" = 0 ] || { printf 'RUN_EXIT build-failed\n'; exit 1; }
python3 - "$R" <<'PY'
import json, sys, pathlib
R = pathlib.Path(sys.argv[1]); W = pathlib.Path('/home/ndizazzo/dev/mesh/mesh-llm/target/specialize/reassess-20260927')
(R / 'run').mkdir(exist_ok=True)
for p in json.loads((W / 'matched-prompts.json').read_text())['prompts']:
    if p['name'] in ('pg19-512', 'pg19-8k', 'wiki-32k'):
        (R / 'run' / f"{p['name']}.txt").write_text(','.join(map(str, p['tokens'])))
PY
rc=0; bash "$R/chain.sh" "$R" || rc=$?
printf 'RUN chain rc=%s\n' "$rc"
printf 'RUN_EXIT %s\n' "$(date --iso-8601=seconds)"
