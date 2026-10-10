T=/tmp/final2; mkdir -p $T
bash /tmp/ptx.sh > $T/ptx.log 2>&1; echo "ptx $?" >> $T/steps.txt
bash /tmp/tools.sh > $T/tools.log 2>&1; echo "tools $?" >> $T/steps.txt
T=$T/spec ORDER="defaults" PROMPTS="pg19-512 story-128" SPEC=mtp4 OUT=256 bash /tmp/spec.sh > $T/spec.out 2>&1; echo "spec $?" >> $T/steps.txt
T=$T/dec PT=final2-prof-20261010 bash /tmp/drun.sh > $T/dec.out 2>&1; echo "dec $?" >> $T/steps.txt
date > $T/finished.txt
