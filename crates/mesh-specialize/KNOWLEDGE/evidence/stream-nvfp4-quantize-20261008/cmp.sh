cd /home/ndizazzo/dev/mesh/worktrees/ninfer-perf-20261003/target/specialize/$1
cat exits.txt; ls finished.txt 2>/dev/null
for f in *.json; do
 echo "$f pf=$(jq -c '[.repetitions[].prefill_input_tokens_per_second|floor]' $f) dec=$(jq -c '[.repetitions[].decode_tokens_per_second|.*10|floor/10]' $f) tok=$(jq -c '[.repetitions[].generated_token_ids]' $f | md5sum | cut -c1-8)"
done
