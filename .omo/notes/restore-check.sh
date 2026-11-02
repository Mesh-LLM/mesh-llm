#!/usr/bin/env bash
# Parent/operator only. This helper must not execute GPU work.
set -euo pipefail
exec 9>/tmp/mesh-specialize-gpu0.lock
flock 9
if [[ $# != 2 ]]; then
    printf 'usage: bash restore-check.sh PATCHED_XTASK MATCHING_PTX\n' >&2
    exit 2
fi
xtask=$(realpath "$1")
ptx=$(realpath "$2")
test -x "$xtask"
test -r "$ptx"
baseline=/data/parity4-evidence-20261025/sched-prefix-bEhfyHeQ
evidence=$(mktemp -d /data/parity4-evidence-20261025/restore-check-XXXXXXXX)
cp "$baseline/sequence.json" "$evidence/sequence.json"
sha256sum "$xtask" "$ptx" "$evidence/sequence.json" > "$evidence/inputs.sha256"
env -i HOME="$HOME" PATH="$PATH" CUDA_VISIBLE_DEVICES=0 \
    MESH_SPECIALIZE_KV_DTYPE=bf16 MESH_SPECIALIZE_SESSION_ZERO=host \
    MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off \
    "$xtask" specialize qwen-request-sequence \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --sequence "$evidence/sequence.json" --ptx "$ptx" --device 0 \
    --output "$evidence/ours.json" > "$evidence/run.log" 2>&1
jq -e --slurpfile old "$baseline/ours.json" --slurpfile sequence "$evidence/sequence.json" '
    .completed == true and .exit_code == 0 and
    (.requests | length) == 5 and
    [.requests[].prompt_token_ids] == $sequence[0].prompts and
    .requests[0].computed_prefill_tokens == 2080 and
    .requests[4].prompt_token_ids == .requests[0].prompt_token_ids and
    .requests[4].generated_token_ids == .requests[0].generated_token_ids and
    .requests[4].generated_token_ids == $old[0].requests[0].generated_token_ids and
    .requests[4].reused_prompt_tokens == 2080 and
    .requests[4].computed_prefill_tokens == 0 and
    .requests[4].identity_check == "matched-and-restored"
' "$evidence/ours.json" > "$evidence/identity-pass.json"
jq --slurpfile old "$baseline/ours.json" '{
    cold_ttft_ms:(.requests[0].ttft_seconds*1000),
    restored_ttft_ms:(.requests[4].ttft_seconds*1000),
    previous_restored_ttft_ms:($old[0].requests[4].ttft_seconds*1000),
    ids_equal:(.requests[4].generated_token_ids == .requests[0].generated_token_ids),
    reused:.requests[4].reused_prompt_tokens,
    computed:.requests[4].computed_prefill_tokens
}' "$evidence/ours.json" | tee "$evidence/summary.json"
printf 'Evidence: %s\n' "$evidence"
