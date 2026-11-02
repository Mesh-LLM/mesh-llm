#!/usr/bin/env bash
# Usage: run-steps.sh <step>... ; "0" builds the HEAD bundle, "final:N" builds step N gates plus the final bundle.
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
for s in "$@"; do
  case $s in
    0) bash $RT/helper-dead/dead-gates.sh 0 $RT/helper-dead-head > $RT/tmp/helper-dead-s0.out 2>&1 ;;
    final:*) n=${s#final:}; bash $RT/helper-dead/dead-gates.sh $n $RT/helper-dead-gates > $RT/tmp/helper-dead-s$n.out 2>&1 ;;
    *) bash $RT/helper-dead/dead-gates.sh $s > $RT/tmp/helper-dead-s$s.out 2>&1 ;;
  esac
  echo "RUN_STEP $s EXIT=$?" >> $RT/tmp/helper-dead-runs.out
done
echo RUN_STEPS_DONE "$@" >> $RT/tmp/helper-dead-runs.out
