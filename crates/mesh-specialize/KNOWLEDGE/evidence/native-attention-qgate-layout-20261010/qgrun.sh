#!/bin/bash
# Conv tap-major token round: ptx, tools, bisect, decode, prefill A/B, MTP4.
R=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003
S=$R/target/specialize
st=/tmp/qgrun.steps
rm -f $st /tmp/qgrun.done
step() { n=$1; shift; "$@"; echo "$n $?" >> $st; }
step ptx bash /tmp/ptx.sh
step tools bash /tmp/tools.sh
step bisect env ORDER=defaults bash /tmp/bisect.sh > /tmp/qg-bisect.txt 2>&1
step drun env T=/tmp/qg-dec PT=qg-prof-20261010 bash /tmp/drun.sh
step ab env T=/tmp/qg-pre PROMPTS="pg19-512 story-128" ARMS="base" bash /tmp/arms.sh
step spec env ORDER=def OUT=256 T=/tmp/qg-spec bash /tmp/spec.sh
echo "ninfer $(systemctl --user is-active ninfer-qwen38)" >> $st
date > /tmp/qgrun.done
