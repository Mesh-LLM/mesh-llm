"""Pinned NInfer Chat Completions receipt admission, with supplied log binding."""
from dataclasses import dataclass
import struct

from boundary import Expectation, Node, Observation, Source, Timing, array, integer, loads, number, require, same, text


@dataclass(frozen=True, slots=True)
class Inputs:
    trial: Source
    mapping: Source
    request_log: Source


def events(source: Source, expected: Expectation) -> tuple[Node, Node, Node]:
    selected: dict[str, list[Node]] = {k: [] for k in ('server_start', 'request_start', 'request_done')}
    order: list[str] = []
    for line in source.raw.splitlines():
        event = Node.parse(loads(line))
        name = text(event.get('event'), 'event')
        if name not in selected:
            continue
        server_id = text(event.get('server_instance_id'), 'server_instance_id')
        if server_id != expected.bindings.get('server_instance_id'):
            continue
        event.equal('schema_version', 21)
        event.equal('artifact_type', 'ninfer_serve_request_log')
        if name != 'server_start':
            request_id = integer(event.child('request').get('request_id'), 'request_id', 2**32 - 1)
            if request_id != expected.bindings.get('request_id'):
                continue
        selected[name].append(event)
        order.append(name)
    require(all(len(items) == 1 for items in selected.values()), 'unique start/request_start/request_done')
    require(order == list(selected), 'event sequence')
    start, begin, done = (selected[k][0] for k in selected)
    stamps = [integer(e.get('timestamp_unix_ms'), 'timestamp_unix_ms', 2**63 - 1)
              for e in (start, begin, done)]
    require(stamps == sorted(stamps), 'event order')
    return start, begin, done


def request_binding(body: Node, request: Node) -> None:
    required = {'model', 'messages', 'max_tokens', 'temperature', 'presence_penalty',
                'frequency_penalty', 'seed', 'stream', 'stream_options', 'chat_template_kwargs'}
    require(required <= set(body.fields) <= required | {'top_k', 'top_p', 'min_p'}, 'request settings')
    body.equal('model', 'qwen3.8-27b')
    body.equal('stream', True)
    body.child('stream_options').equal('include_usage', True)
    body.child('chat_template_kwargs').equal('enable_thinking', False)
    require(set(body.child('stream_options').fields) == {'include_usage'} and
            set(body.child('chat_template_kwargs').fields) == {'enable_thinking'}, 'nested request settings')
    messages = array(body.get('messages'), 'messages')
    require(len(messages) == 1, 'one user message')
    Node.parse(messages[0]).equal('role', 'user')
    require(set(Node.parse(messages[0]).fields) == {'role', 'content'}, 'text message fields')
    text(Node.parse(messages[0]).get('content'), 'message content')
    request.equal('model', 'qwen3.8-27b')
    request.equal('message_count', 1)
    request.equal('media_item_count', 0)
    request.equal('tool_count', 0)
    request.equal('protocol', 'openai_chat_completions')
    request.equal('stream', True)
    request.equal('enable_thinking', False)
    request.equal('requested_output_tokens_source', 'client')
    sampling = request.child('sampling')
    for key in ('temperature', 'presence_penalty', 'frequency_penalty'):
        require(number(body.get(key), key) == 0 and number(sampling.get(key), key) == 0, key)
    seed = integer(body.get('seed'), 'seed', 2**32 - 1)
    sampling.equal('seed', seed)
    for key in ('top_k', 'top_p', 'min_p'):
        value = number(sampling.get(key), key)
        require(value <= (248320 if key == 'top_k' else 1), key)
        if key == 'top_k':
            integer(sampling.get(key), key, 248320)
        if key in body.fields:
            if key == 'top_k':
                require(integer(body.get(key), key, 248320) == value, key)
            else:
                supplied = number(body.get(key), key)
                require(supplied <= 1, key)
                require(struct.unpack('!f', struct.pack('!f', supplied))[0] == value, key)


def collect(inputs: Inputs, expected: Expectation) -> Observation:
    trial = inputs.trial.node()
    trial.equal('error', None)
    trial.equal('id', expected.bindings.get('trial_id'))
    entries = array(loads(inputs.mapping.raw), 'map')
    require(len(entries) == 1, 'exactly one map entry')
    entry = Node.parse(entries[0])
    entry.equal('id', expected.bindings.get('trial_id'))
    entry.equal('input_tokens', expected.prompt_tokens)
    body = trial.child('request_body')
    require(same(body.fields, entry.child('request_body').fields), 'request_body')
    body.equal('max_tokens', expected.requested_output_tokens)
    warmup = entry.count('warmup_output_tokens')
    require(warmup < expected.requested_output_tokens, 'measured output differs from warmup')
    start, begin, done = events(inputs.request_log, expected)
    engine = start.child('engine')
    engine.equal('kv_capacity', expected.capacity)
    engine.equal('max_context', expected.capacity)
    storage = text(engine.get('kv_cache'), 'kv_cache')
    require({'bf16': 'bf16', 'fp8-e4m3-row256': 'fp8'}.get(storage) == expected.kv, 'kv_cache')
    engine.equal('prefix_reuse', False)
    engine.equal('max_concurrency', 1)
    backend, window = {'off': ('none', 0), 'mtp1': ('mtp', 1), 'mtp4': ('mtp', 4)}[expected.mode]
    engine.equal('speculative_backend', backend)
    engine.equal('speculative_draft_window', window)
    start.child('server').equal('public_model_id', 'qwen3.8-27b')
    request = done.child('request')
    require(same(request.fields, begin.child('request').fields), 'start/done request')
    request.equal('requested_output_tokens', expected.requested_output_tokens)
    request_binding(body, request)
    result = done.child('result')
    count = result.count('completion_tokens')
    require(1 <= count <= expected.requested_output_tokens, 'completion count')
    result.equal('prompt_tokens', expected.prompt_tokens)
    result.equal('computed_prefill_tokens', expected.prompt_tokens)
    result.equal('prefix_cache_hit_tokens', 0)
    observation = trial.child('observation')
    finish = observation.get('finish_reason')
    require((finish == 'length' and count == expected.requested_output_tokens and
             result.get('finish_reason') == 'output_limit') or
            (finish == 'stop' and result.get('finish_reason') == 'stop_token'), 'finish reason/count')
    usage = observation.child('usage')
    usage.equal('prompt_tokens', expected.prompt_tokens)
    usage.equal('completion_tokens', count)
    usage.equal('total_tokens', expected.prompt_tokens + count)
    usage.child('prompt_tokens_details').equal('cached_tokens', 0)
    timings = observation.child('timings')
    timings.equal('predicted_n', count)
    timings.equal('prompt_n', expected.prompt_tokens)
    timings.equal('cache_n', 0)
    seconds = number(timings.get('predicted_ms'), 'predicted_ms') / 1000
    stored_rate = timings.get('predicted_per_second')
    if count == 1:
        require(number(stored_rate, 'singleton predicted rate') == 0, 'singleton predicted rate')
        stored_rate = None
    timing = Timing.parse(count, seconds, stored_rate)
    if 'records' in observation.fields:
        terminal = []
        for record in array(observation.get('records'), 'records'):
            data = Node.parse(record).child('data')
            for item in array(data.fields.get('choices', []), 'choices'):
                choice = Node.parse(item)
                delta = choice.child('delta')
                require(not terminal or not any(delta.fields.get(key) for key in
                                                ('content', 'reasoning_content', 'tool_calls')),
                        'output after terminal SSE timing')
                reason = choice.get('finish_reason')
                if reason is not None:
                    require(reason == finish, 'SSE finish reason')
            if 'timings' in data.fields:
                terminal.append(data)
        require(len(terminal) == 1, 'one terminal SSE timing')
        require(same(terminal[0].child('timings').fields, timings.fields), 'terminal timings')
        terminal[0].equal('model', 'qwen3.8-27b')
        if 'usage' in terminal[0].fields:
            require(same(terminal[0].child('usage').fields, usage.fields), 'terminal usage')
    return Observation('ninfer', expected.mode, expected.kv, expected.capacity,
                       expected.prompt_tokens, expected.requested_output_tokens, count,
                       'ninfer-d44ab584-chat-predicted-first-to-last-commit', timing, None,
                       'synchronized-commit-tail', 'supplied-trial-to-server-request-binding',
                       (inputs.trial, inputs.mapping, inputs.request_log))
