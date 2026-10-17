import copy
import hashlib
import json

from boundary import Json, Node, Source


def source(value: Json) -> Source:
    raw = json.dumps(value)
    return Source('fixture', hashlib.sha256(raw.encode()).hexdigest(), raw)


def expectation(engine: str, mode: str = 'off') -> Node:
    base: dict[str, Json] = dict(mode=mode, kv='bf16', capacity=40960,
                                 prompt_tokens=106, requested_output_tokens=6)
    if engine == 'ours':
        base.update(prompt_token_ids_sha256_le_u32=hashlib.sha256(b'\x01\x00\x00\x00' * 106).hexdigest(),
                    model_sha256='a' * 64, ptx_sha256='b' * 64)
    else:
        base.update(trial_id='story-128-rep3', request_id=2,
                    server_instance_id='serve-17238-1792192726466521')
    return Node(base)


def ours_receipt(mode: str = 'off') -> Node:
    rep: dict[str, Json] = dict(repetition=1, prefill_input_tokens=106,
                                prefill_cursor_past=106, final_cursor_past=111,
                                generated_token_ids=[760, 9662, 3, 4, 5, 6],
                                decode_interval_count=5, cursor_poisoned=False,
                                committed_output_timing=dict(contract='accepted-output-commit-wall-v1',
                                                             output_tokens=6, commit_groups=6,
                                                             wall_seconds=0.05, tokens_per_second=100.0))
    execution: dict[str, Json] = dict(execution='stream', stream_forward=dict(kv_dtype='bf16'))
    if mode != 'off':
        execution.update(speculation_mode=mode, speculation_stop='none')
        depth = {'mtp1': 1, 'mtp4': 4}[mode]
        accepted = [1, 1, 0] if depth == 1 else [3, 0]
        rep['speculation'] = dict(mode=mode, depth=depth, rounds=len(accepted),
                                  accepted_per_round=accepted, accepted=sum(accepted),
                                  discarded_after_stop=0, stop='none', stopped=False,
                                  verify_argmax_chain_equal=True, verify_chain_mismatched_rounds=0)
        Node.parse(rep['committed_output_timing']).fields['commit_groups'] = len(accepted) + 1
    return Node(dict(completed=True, kind='resident-model-fixed-token-benchmark', schema_version=1,
                     repetition_count=1, speculation_mode=mode, configured_capacity=40960,
                     prompt_tokens=106, fixed_output_tokens=6, requested_final_cursor_past=111,
                     prompt_token_ids=[1] * 106, model_source=dict(source_sha256='a' * 64),
                     ptx_sha256='b' * 64, execution=execution, repetitions=[rep]))


def ninfer_receipts() -> tuple[Node, list[Json], list[Json]]:
    body: dict[str, Json] = dict(model='qwen3.8-27b', messages=[dict(role='user', content='A story')],
                                 max_tokens=6, temperature=0, presence_penalty=0.0,
                                 frequency_penalty=0.0, seed=1393, stream=True,
                                 stream_options=dict(include_usage=True),
                                 chat_template_kwargs=dict(enable_thinking=False))
    usage: dict[str, Json] = dict(completion_tokens=6, prompt_tokens=106, total_tokens=112,
                                  prompt_tokens_details=dict(cached_tokens=0))
    timings: dict[str, Json] = dict(predicted_n=6, predicted_ms=50.0,
                                    predicted_per_second=100.0, prompt_n=106, cache_n=0)
    trial = Node(dict(id='story-128-rep3', request_body=body, error=None,
                      observation=dict(usage=usage, timings=timings, finish_reason='length',
                                       records=[dict(data=dict(model='qwen3.8-27b', usage=usage,
                                                               timings=timings))])))
    mapping: list[Json] = [dict(id='story-128-rep3', input_tokens=106,
                                request_body=copy.deepcopy(body), warmup_output_tokens=3)]
    request: dict[str, Json] = dict(request_id=2, requested_output_tokens=6,
                                    requested_output_tokens_source='client', model='qwen3.8-27b',
                                    message_count=1, media_item_count=0, tool_count=0,
                                    protocol='openai_chat_completions', stream=True,
                                    enable_thinking=False,
                                    sampling=dict(temperature=0.0, presence_penalty=0.0,
                                                  frequency_penalty=0.0, seed=1393,
                                                  top_k=20, top_p=0.800000011920929, min_p=0.0))
    common: dict[str, Json] = dict(schema_version=21, artifact_type='ninfer_serve_request_log',
                                   server_instance_id='serve-17238-1792192726466521')
    start = dict(common, event='server_start', timestamp_unix_ms=1000,
                 engine=dict(kv_capacity=40960, max_context=40960, kv_cache='bf16',
                             prefix_reuse=False, max_concurrency=1,
                             speculative_backend='mtp', speculative_draft_window=1),
                 server=dict(public_model_id='qwen3.8-27b'))
    begin = dict(common, event='request_start', timestamp_unix_ms=1100, request=copy.deepcopy(request))
    done = dict(common, event='request_done', timestamp_unix_ms=1200, request=request,
                result=dict(completion_tokens=6, computed_prefill_tokens=106, prompt_tokens=106,
                            prefix_cache_hit_tokens=0, finish_reason='output_limit'))
    return trial, mapping, [start, begin, done]
