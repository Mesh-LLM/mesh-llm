#!/usr/bin/env bash
P=/home/ndizazzo/dev/mesh/worktrees/rematch-20261023/prefill-profile
SERVE=/home/ndizazzo/dev/oss/ninfer/build/apps/ninfer-serve
while pgrep -f "bash prefill-profile.sh" >/dev/null; do
  for kv in fp8 bf16; do for p in pg19-8k wiki-32k; do
    t=ninfer-$kv-$p
    if [ -s "$P/$t.timed.json" ] && [ ! -e "$P/$t.nsys-rep" ] && [ ! -e "$P/$t.stopped" ]; then
      sleep 15
      pid=$(pgrep -f "^$SERVE ")
      if [ -n "$pid" ]; then kill -INT $pid; date +%T > "$P/$t.stopped"; echo "WATCH stopped $t pid=$pid"; fi
    fi
  done; done
  sleep 10
done
echo WATCH_EXIT
