def demand($condition; $message): if $condition then . else error($message) end;
def median: sort | (.[(length-1)/2|floor] + .[length/2|floor])/2;
def oracle:
  .all_passed == true and .component_failures == 0 and .rounding_failures == 0 and .head_l2_failures == 0;
def outputs:
  .all_passed == true and .inputs_and_guards_unchanged == true and .partial_finite_and_neutral == true
  and (.direct|oracle) and (.predecoded|oracle);
def hashes: type == "object" and length == 5 and all(.[]; test("^[a-f0-9]{64}$"));
def positive: type == "number" and isfinite and . > 0;
def arms: ["direct_fp8_v1_partial_reduce","predecoded_bf16_v2_partial_reduce","decode_k_v_with_status_writes","decode_k_v_with_status_writes_bf16_v2_partial_reduce"];
demand(.ptx_sha256 == "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e"; "PTX hash") |
if .all_passed != true then
  demand(.timing == null; "timing present despite correctness failure") |
  {verdict:"FAIL",error,completed_correctness_cases:(.correctness//[]|length),timing_absent:true,correctness}
else
  demand(.kind == "fp8-verify-path-check"; "kind") |
  demand(([.correctness[]|[.rows,.past,.capacity]]) == [[2,15,40960],[5,28,40960],[2,31,40960],[5,63,40960],[5,32767,40960]]; "five shapes") |
  demand(all(.correctness[]; .all_passed == true and .decoded_k_v_exact_cpu_bits == true and .all_decode_status_zero == true and .unused_capacity_does_not_affect_outputs == true and (.fixture_sha256|hashes) and (.alternate_poison_sha256|hashes) and (.original_poison|outputs) and (.alternate_poison|outputs)); "correctness gate") |
  demand(.timing.all_passed == true and (.timing.post_timing_correctness|outputs) and .timing.decoded_k_v_exact_cpu_bits == true and .timing.all_decode_status_zero == true and .timing.individual_timed_sample_write_coverage == false and .timing.untimed_poisoned_write_coverage == arms; "timing correctness/coverage") |
  demand(.timing.rounds == 3 and .timing.warmups_per_scope == 5 and .timing.samples_per_scope_per_order_per_round == 20 and .timing.ab_order == arms and .timing.ba_order == (arms|reverse); "ordering/counts") |
  demand((.timing.scopes|keys) == (arms|sort) and (.timing.raw_rounds_us|length) == 3 and all(.timing.raw_rounds_us[]; length == 2 and all(.[]; length == 4 and all(.[]; length == 20 and all(.[]; positive)))); "raw rounds") |
  . as $report |
  demand(all(range(0;4); . as $index | arms[$index] as $arm | $report.timing.scopes[$arm] as $scope |
    $scope.ab_us == [$report.timing.raw_rounds_us[][0][$index][]] and $scope.ba_us == [$report.timing.raw_rounds_us[][1][$index][]]
    and ($scope.ab_us|length) == 60 and ($scope.ba_us|length) == 60
    and ($scope.ab_us|median) == $scope.ab_median_us and ($scope.ba_us|median) == $scope.ba_median_us
    and (($scope.ab_us+$scope.ba_us)|median) == $scope.median_us); "raw arrays/medians") |
  {verdict:"PASS",correctness_cases:5,medians:[.timing.scopes|to_entries[]|{scope:.key,ab_recomputed_us:(.value.ab_us|median),ba_recomputed_us:(.value.ba_us|median),pooled_recomputed_us:((.value.ab_us+.value.ba_us)|median)}],individual_timed_sample_write_coverage:false}
end
