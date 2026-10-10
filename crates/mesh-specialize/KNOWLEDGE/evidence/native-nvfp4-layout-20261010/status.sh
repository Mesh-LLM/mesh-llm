#!/usr/bin/env bash
# One-shot view of Carrack test progress: what is running now, recent events, step logs, GPU.
N=${1:-25}
echo "== $(date '+%F %T')"
echo "== running (elapsed s, what)"
ps -eo pid,etimes,args --sort=etimes | awk '
  /[x]task specialize|[c]ompute-sanitizer/ && $3 !~ /timeout|systemd-run/ && !/awk/ {
    out=""; for (i=1;i<=NF;i++) if ($i=="--output") out=$(i+1)
    cmd=""; for (i=1;i<=NF;i++) if ($i=="specialize") { cmd=$(i+1); break }
    tool=""; for (i=1;i<=NF;i++) if ($i=="--tool") tool=" ["$(i+1)"]"
    printf "  pid %s %6ss %s%s -> %s\n", $1, $2, cmd, tool, out }'
ps -eo pid,etimes,args | awk '/bash .*\/(tmp|specialize)\/[^ ]*\.sh/ && !/awk|status\.sh/ {printf "  pid %s %6ss %s\n",$1,$2,substr($0,index($0,$3))}'
echo "== last $N progress events (/tmp/progress.log)"
tail -n "$N" /tmp/progress.log 2>/dev/null
for f in $(ls -t /tmp/*.steps 2>/dev/null | head -2); do echo "== $f"; cat "$f"; done
echo "== gpu0"
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo "ninfer-qwen38: $(systemctl --user is-active ninfer-qwen38)"
