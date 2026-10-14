#!/usr/bin/env bash
set -Eeuo pipefail
W=/home/ndizazzo/dev/mesh/worktrees/promptv-op-20261014.ZE3ikm
OUT=$W/promptv-op
export PATH=/opt/cuda/bin:/usr/bin:/bin
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUT"
exec >"$W/promptv-op.console.log" 2>&1
before_n=unknown before_b=unknown locked=0
cleanup() {
    local original=$? rc restored=1 health=000 after_n after_b
    trap - EXIT INT TERM HUP
    set +e
    rc=$original
    if [ "$before_n" = active ]; then
        if ! systemctl --user start ninfer-qwen38.service; then restored=0; fi
    fi
    if [ "$before_b" = active ]; then
        if ! systemctl --user start battlecity-comfy.service; then restored=0; fi
    fi
    if [ "$before_n" = active ]; then
        for ((i=0;i<180;i++)); do
            health=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 http://127.0.0.1:1235/health)
            if [ "$health" = 200 ]; then break; fi
            sleep 1
        done
        if [ "$health" != 200 ]; then restored=0; fi
    fi
    after_n=$(systemctl --user is-active ninfer-qwen38.service)
    after_b=$(systemctl --user is-active battlecity-comfy.service)
    if [ "$locked" = 1 ] && { [ "$before_n" != "$after_n" ] || [ "$before_b" != "$after_b" ]; }; then restored=0; fi
    if [ "$restored" != 1 ]; then rc=99; fi
    jq -n --arg bn "$before_n" --arg bb "$before_b" --arg an "$after_n" --arg ab "$after_b" --arg health "$health" --argjson restored "$restored" '{restored:($restored==1),services_before:{"ninfer-qwen38.service":$bn,"battlecity-comfy.service":$bb},services_after:{"ninfer-qwen38.service":$an,"battlecity-comfy.service":$ab},health_http:($health|tonumber),health_required:($bn=="active")}' > "$OUT/cleanup.json"
    jq -n --argjson rc "$rc" --argjson original "$original" '{exit_code:$rc,measurement_exit_code:$original}' > "$OUT/task-exit.json"
    printf 'EXIT=%s\n' "$rc"
    tmux wait-for -S promptv-op-done
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w 7200 9
locked=1
if before_n=$(systemctl --user is-active ninfer-qwen38.service); then :; fi
if before_b=$(systemctl --user is-active battlecity-comfy.service); then :; fi
if [ "$before_n" = active ]; then systemctl --user stop ninfer-qwen38.service; fi
if [ "$before_b" = active ]; then systemctl --user stop battlecity-comfy.service; fi
nvidia-smi -i 0 --query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "$OUT/gpu-before.csv"
for rep in 1 2 3; do
    "$W/bundle/xtask" specialize candidate-prompt-v-fp16-check --ptx "$W/bundle/probes.ptx" --device 0 --output "$OUT/run-$rep.json"
done
jq -s '{schedules_identical:false,rows:2048,runs:3,scope:"operator-only; format and schedule differ; not model attribution",results:([.[].cases[]]|group_by(.keys)|map({keys:.[0].keys,bf16_medians_us:map(.kernels[0].timing.median_us),fp16_medians_us:map(.kernels[1].timing.median_us),bf16_median_us:(map(.kernels[0].timing.median_us)|sort|.[1]),fp16_median_us:(map(.kernels[1].timing.median_us)|sort|.[1]),errors:map(.errors)}|. + {fp16_over_bf16:(.fp16_median_us/.bf16_median_us)})),all_passed:all(.[];.all_passed)}' "$OUT/run-1.json" "$OUT/run-2.json" "$OUT/run-3.json" > "$OUT/result.json"
nvidia-smi -i 0 --query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv > "$OUT/gpu-after.csv"
