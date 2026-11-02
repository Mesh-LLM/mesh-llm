# Scorer success alone does not establish arithmetic selection or application.
. as $report |
.stream_forward as $s |
["MESH_SPECIALIZE_GDN_CANONICAL_INPUT", "MESH_SPECIALIZE_GDN_CANONICAL_OUTPUT",
 "MESH_SPECIALIZE_GDN_VERIFY_MLP", "MESH_SPECIALIZE_GDN_VERIFY_ATTENTION"] as $keys |
($report.environment | [ $keys[] as $key | select(.[$key] == "on") ] | length == 4) as $exact |
$s.gdn_fusion_schedule.canonical_input as $g |
def count_is($n): type == "number" and floor == . and (if $n == 0 then . == 0 else . > 0 end);
def exact_counts($n):
    all($g.qkv_enqueues, $g.z_enqueues, $g.output.enqueues,
        $g.verify_mlp.nvfp4_swiglu_enqueues, $g.verify_mlp.nvfp4_down_add_enqueues,
        $g.verify_mlp.fp8_gate_enqueues, $g.verify_mlp.fp8_up_enqueues,
        $g.verify_mlp.fp8_silu_enqueues, $g.verify_mlp.fp8_down_add_enqueues,
        $g.verify_attention.q_with_gate_enqueues, $g.verify_attention.k_enqueues,
        $g.verify_attention.v_enqueues, $g.verify_attention.output_add_enqueues,
        $g.verify_attention.split_reduce_enqueues; count_is($n)) and
    (if $n == 0 then
        ($g.conv_enqueues | count_is(0)) and ($g.recorded_conv_enqueues | count_is(0))
     else
        # Teacher-forced scoring uses an unrecorded verify, unlike MTP verify.
        ($g.conv_enqueues | count_is(1))
     end);
.all_passed == true and .execution == "stream" and
.score_mode == $mode and .forward_rows == 512 and
.context_tokens == $context and .stride_tokens == ($context / 2) and
.full_logit_hash.enabled == true and
(.streams | length) == 4 and
all(.streams[]; (.full_logits_sha256 | type) == "string" and
    (.full_logits_sha256 | length) == 64) and
([.streams[] | {id,domain,tokens:.input_tokens,sha256_le_u32:.input_tokens_sha256}] | sort_by(.id)) ==
    ($corpus[0].streams | sort_by(.id)) and
$s.kv_dtype == $kv and
(if $arm == "off" then
    all($control[0][$kv] | to_entries[];
        $report.environment[.key] == .value) and
    .profiles.fp8 == "exact-a8-v1" and
    .profiles.nvfp4 == "nvfp4-native-prefill-integer-decode-v1" and
    .profiles.attention == "bf16-fp64-v1" and
    $s.fp8_decode_schedule.selected_baseline > 0 and
    $s.fp8_decode_schedule.selected_a16 == 0 and
    $s.fp8_decode_schedule.selected_vector16 == 0 and
    $s.fp8_prefill_schedule.profile_compatible == false and
    $s.fp8_prefill_schedule.selected_ninfer == 0 and
    $s.fp8_residual_schedule.selected_fused == 0 and
    $s.nvfp4_swiglu_schedule.selected_a16 == 0 and
    $s.nvfp4_down_decode.selected_a16_add == 0 and
    $s.head_schedule.selected_mma == 0 and
    $s.gdn_fusion_schedule.selected_norm_gating == 0 and
    $s.gdn_fusion_schedule.selected_conv == 0 and
    $s.gdn_fusion_schedule.verify_fused_rows_enabled == false and
    $s.norm_kernel.schedule == "legacy" and
    $s.decode_norm.schedule == "legacy" and
    $s.prefill_small_kernels.enabled == false and
    $s.prefill_residual_norm.enabled == false and
    $s.verify_schedule.handles_resolved == false and
    $s.split_attention == null and $s.staged_attention == null and
    $s.prompt_attention == null and $s.kv_fp8_direct == null and
    $s.kv_fp8_direct_launches == 0 and
    (if $kv == "fp8" then
        $s.kv_fp8_encode_launches > 0 and $s.kv_fp8_decode_launches > 0
     else $s.kv_fp8_encode_launches == 0 and $s.kv_fp8_decode_launches == 0 end)
 else
    (if $exact then
        $s.canonical_target.enabled == false and $g.full_canonical_precedence == false and
        $g.requested == true and $g.handles_resolved == true and
        $g.output.requested == true and $g.output.handle_resolved == true and
        $g.verify_mlp.requested == true and $g.verify_mlp.handles_resolved == true and
        $g.verify_attention.requested == true and $g.verify_attention.handles_resolved == true and
        (if $mode == "verify" then exact_counts(1) else exact_counts(0) end)
     else true end) and
    .profiles.fp8 == "native-fp8-prefill-v1" and
    $s.fp8_prefill_schedule.selected_ninfer > 0 and
    $s.fp8_decode_schedule.selected_a16 > 0 and
    $s.fp8_residual_schedule.selected_fused > 0 and
    $s.nvfp4_swiglu_schedule.selected_a16 > 0 and
    $s.nvfp4_down_decode.selected_a16_add > 0 and
    $s.gdn_fusion_schedule.selected_norm_gating > 0 and
    $s.gdn_fusion_schedule.selected_conv > 0 and
    $s.head_schedule.selected_mma > 0 and
    $s.norm_kernel.schedule == "v2" and
    $s.prefill_residual_norm.arithmetic == "exact" and
    $s.prefill_small_kernels.fp8_quantize.mode == "Exact" and
    (if $mode == "verify" and ($exact | not) then
        $s.verify_schedule.handles_resolved == true and
        $s.verify_schedule.selected_fp8_w16s1 > 0 and
        $s.verify_schedule.selected_nvfp4_swiglu > 0 and
        $s.verify_schedule.epilogues.down_add.dispatches > 0 and
        $s.verify_schedule.epilogues.down_v2.dispatches > 0 and
        $s.verify_schedule.epilogues.fp8_swiglu.dispatches > 0 and
        $s.verify_schedule.fp8_pair.launches > 0
     else true end) and
    (if $kv == "fp8" then
        $s.kv_fp8_direct_launches > 0 and
        $s.kv_fp8_direct.kv_fp8_grouped.dispatch_count > 0 and
        (if $mode == "verify" and ($exact | not) then
            $s.kv_fp8_direct.kv_fp8_verify_v2.dispatch_count > 0
         else true end)
     else true end)
 end)
