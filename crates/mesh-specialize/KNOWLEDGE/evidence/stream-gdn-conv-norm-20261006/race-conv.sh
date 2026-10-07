S=/home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize
cd $S
TOOLS=racecheck REGEX=causal_conv4_ninfer_prefill bash $S/san-conv-20261006.sh conv-race-c-20261006
TOOLS=racecheck REGEX=gdn_gated_rms_norm_ninfer bash $S/san-conv-20261006.sh conv-race-n-20261006
date > /tmp/race-conv.done
