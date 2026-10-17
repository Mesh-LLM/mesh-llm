"""Resident fixed-token benchmark receipt admission."""
import hashlib

from boundary import Expectation, Node, Observation, Source, Timing, array, integer, require


def token_ids(node: Node, key: str) -> tuple[int, ...]:
    return tuple(integer(value, key, 2**32 - 1) for value in array(node.get(key), key))


def collect(report: Source, expected: Expectation) -> Observation:
    root = report.node()
    root.equal('completed', True)
    root.equal('kind', 'resident-model-fixed-token-benchmark')
    root.equal('schema_version', 1)
    root.equal('repetition_count', 1)
    root.equal('speculation_mode', expected.mode)
    root.equal('configured_capacity', expected.capacity)
    root.equal('prompt_tokens', expected.prompt_tokens)
    root.equal('fixed_output_tokens', expected.requested_output_tokens)
    root.equal('requested_final_cursor_past', expected.prompt_tokens + expected.requested_output_tokens - 1)
    root.child('model_source').equal('source_sha256', expected.bindings.get('model_sha256'))
    root.equal('ptx_sha256', expected.bindings.get('ptx_sha256'))
    execution = root.child('execution')
    execution.equal('execution', 'stream')
    if expected.mode != 'off' or 'speculation_mode' in execution.fields:
        execution.equal('speculation_mode', expected.mode)
    execution.child('stream_forward').equal('kv_dtype', expected.kv)
    prompt = token_ids(root, 'prompt_token_ids')
    digest = hashlib.sha256(b''.join(token.to_bytes(4, 'little') for token in prompt)).hexdigest()
    require(len(prompt) == expected.prompt_tokens and
            digest == expected.bindings.get('prompt_token_ids_sha256_le_u32'), 'prompt IDs/hash')
    repetitions = array(root.get('repetitions'), 'repetitions')
    require(len(repetitions) == 1, 'exactly one repetition')
    rep = Node.parse(repetitions[0])
    rep.equal('repetition', 1)
    rep.equal('prefill_input_tokens', expected.prompt_tokens)
    rep.equal('prefill_cursor_past', expected.prompt_tokens)
    ids = token_ids(rep, 'generated_token_ids')
    require(1 <= len(ids) <= expected.requested_output_tokens, 'retained IDs')
    integer(rep.get('decode_interval_count'), 'decode_interval_count')
    discarded, groups = 0, len(ids)
    if expected.mode == 'off':
        require('speculation' not in rep.fields, 'plain has no MTP report')
        require(len(ids) == expected.requested_output_tokens, 'plain output count')
        rep.equal('decode_interval_count', len(ids) - 1)
        rep.equal('cursor_poisoned', False)
    else:
        spec = rep.child('speculation')
        depth = {'mtp1': 1, 'mtp4': 4}[expected.mode]
        spec.equal('mode', expected.mode)
        spec.equal('depth', depth)
        spec.equal('verify_argmax_chain_equal', True)
        spec.equal('verify_chain_mismatched_rounds', 0)
        accepted = tuple(integer(v, 'accepted_per_round', depth)
                         for v in array(spec.get('accepted_per_round'), 'accepted_per_round'))
        rounds = spec.count('rounds')
        require(rounds == len(accepted), 'round count')
        spec.equal('accepted', sum(accepted))
        discarded = spec.count('discarded_after_stop')
        require(len(ids) + discarded == 1 + rounds + sum(accepted), 'accepted/retained total')
        require(len(ids) + discarded <= expected.requested_output_tokens, 'emitted output limit')
        stop = spec.get('stop')
        require(stop in ('none', 'eos'), 'stop policy')
        execution.equal('speculation_stop', stop)
        stopped = spec.get('stopped')
        require(type(stopped) is bool, 'stopped')
        if stopped:
            require(stop == 'eos' and ids[-1] in (248044, 248046) and
                    not any(t in (248044, 248046) for t in ids[:-1]), 'retained EOS')
            require(discarded <= (accepted[-1] if accepted else 0), 'discarded tail')
        else:
            require(discarded == 0 and len(ids) == expected.requested_output_tokens, 'completion count')
            require(stop != 'eos' or not any(t in (248044, 248046) for t in ids), 'unreported EOS')
        groups = rounds + 1
    final = expected.prompt_tokens + len(ids) - 1 + discarded
    require(final <= expected.capacity, 'final cursor capacity')
    rep.equal('final_cursor_past', final)
    timing = rep.child('committed_output_timing')
    timing.equal('contract', 'accepted-output-commit-wall-v1')
    timing.equal('output_tokens', len(ids))
    timing.equal('commit_groups', groups)
    parsed = Timing.parse(len(ids), timing.get('wall_seconds'), timing.get('tokens_per_second'))
    return Observation('ours', expected.mode, expected.kv, expected.capacity,
                       expected.prompt_tokens, expected.requested_output_tokens, len(ids),
                       'accepted-output-commit-wall-v1', parsed, groups,
                       'host-commit-with-possibly-queued-maintenance',
                       'supplied-artifact-and-prompt-bindings', (report,))
