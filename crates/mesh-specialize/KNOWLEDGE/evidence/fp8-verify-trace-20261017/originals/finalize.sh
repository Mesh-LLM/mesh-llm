#!/usr/bin/env bash
set -Eeuo pipefail
R=$(dirname "$(realpath "$0")")
python3 -m py_compile "$R/analyze.py"
python3 "$R/analyze.py" "$R" > "$R/analysis.log" 2>&1
systemctl --user show fp8-verify-JGftTh.service ninfer-qwen38.service battlecity-comfy.service -p Id -p ActiveState -p SubState -p MainPID -p Result > "$R/final-services.txt"
[[ $(systemctl --user is-active ninfer-qwen38.service) == active ]]
[[ $(systemctl --user is-active battlecity-comfy.service || true) == inactive ]]
[[ $(systemctl --user show fp8-verify-JGftTh.service -p MainPID --value) == 0 ]]
health=$(curl -s -o "$R/final-health-body.txt" -w '%{http_code}' --max-time 3 http://127.0.0.1:1235/health)
[[ $health == 200 ]]
ps -eo pid,ppid,pgid,args > "$R/final-processes.txt"
remaining=0
while read -r pgid; do
    if kill -0 -- "-$pgid" 2>/dev/null; then remaining=$((remaining+1)); fi
done < "$R/owned-pgids.txt"
[[ $remaining == 0 ]]
jq -n --arg health "$health" --argjson groups "$remaining" --arg time "$(date --iso-8601=seconds)" \
    '{health_http:$health,owned_groups_remaining:$groups,ninfer:"active",comfy:"inactive",task_unit:"inactive",observer:"exited",time:$time}' > "$R/final-receipt.json"
cd "$R"
files=()
for file in *.sh *.py *.json *.md *.txt *.csv *.env *.argv *.rc *.log *.sql *.sqlite *.nsys-rep *.sha256; do
    [[ $file == hashes-verified.log ]] || files+=("$file")
done
sha256sum -- "${files[@]}" > SHA256SUMS
sha256sum -c SHA256SUMS > hashes-verified.log
cat final-receipt.json
