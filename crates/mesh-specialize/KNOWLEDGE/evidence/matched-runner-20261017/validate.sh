#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
temp=$(mktemp -d)
export PYTHONPYCACHEPREFIX=$temp/pycache
for script in "$here"/*.sh; do bash -n "$script"; done
python3 -m py_compile "$here"/*.py
python3 -m unittest discover -s "$here" -p test_contract.py
bash "$here/test_lifecycle.sh"
for case in happy failure; do
  mkdir "$temp/$case"
  cp "$here/../optimization-runner-20261013/cli-proof-B/$case/"{samples.jsonl,cells.txt} "$temp/$case/"
  rc=0
  bash "$here/report.sh" "$temp/$case" 7 || rc=$?
  printf '%s report+gate exit=%s artifacts=%s\n' "$case" "$rc" "$temp/$case"
  if [[ $case == happy ]]; then test "$rc" = 0; else test "$rc" = 1; fi
done
