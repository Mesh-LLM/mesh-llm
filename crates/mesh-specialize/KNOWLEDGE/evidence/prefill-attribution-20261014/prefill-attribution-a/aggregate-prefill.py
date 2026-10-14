import collections
import json
import pathlib
import statistics
import sys

out = pathlib.Path(sys.argv[1])

def identity(g):
    k = g['kernel']
    if k == 'fp8_a8_prefill_tma_mxf8_t128r256_pair':
        if g['grid'][0] == 1024:
            return 'FP8 A8 paired GDN QKV/Z', 'FP8 A8 GEMM QKV', k
        return 'FP8 A8 paired attention K/V', 'FP8 A8 GEMM QKV', k
    if k == 'fp8_a8_prefill_tma_mxf8_t128r256':
        if g['grid'][0] == 768:
            return 'FP8 A8 attention Q/gate', 'FP8 A8 GEMM QKV', k
        return 'FP8 A8 O + FP8 MLP down (shared family)', 'FP8 A8 GEMM O/down', k
    names = {
        'nvfp4_a4_swiglu_prefill_tma_ldm': ('A4 fused gate/up + SwiGLU TMA LDM', 'A4/NVFP4 GEMM + SwiGLU'),
        'nvfp4_a4_linear_add_prefill_tma_ldm': ('A4 down + linear-add TMA LDM', 'A4/NVFP4 GEMM + linear-add'),
        'fp8_a8_swiglu_prefill_mxf8': ('FP8 A8 gate/up + SwiGLU MXF8', 'FP8 A8 GEMM gate-up + SwiGLU'),
    }
    if k in names:
        return *names[k], k
    if k.startswith('attention_'):
        cls = 'attention'
    elif k.startswith('gdn_') or k.startswith('causal_conv'):
        cls = 'GDN/conv'
    elif 'norm' in k:
        cls = 'norm'
    elif k == 'residual_add_bf16':
        cls = 'linear-add'
    else:
        cls = 'other'
    return k, cls, k

result = {
    'method': 'Three fresh qwen-model-bench processes per length; each discards its full-prompt warmup, runs one uninstrumented timed repetition with 8 output tokens, then runs a separate fresh-session synchronized CUDA-event prefill capture. Arithmetic means across three repetitions; counts per capture. Percent denominator is mean target prefill wall time, not profile sum.',
    'scope': 'Raw-token target prefill including final logits and first greedy token; 2048-row default chunks. Capture excludes host allocations/copies and serializes every measured launch. Near agreement with wall time is observed, not guaranteed.',
    'flags': {'all_MESH_SPECIALIZE_unset_except': {'MESH_SPECIALIZE_SPECULATION': 'off', 'MESH_SPECIALIZE_STREAM_PROFILE': 'prefill'}, 'capacity': 40960, 'CUDA_VISIBLE_DEVICES': '0', 'output_tokens': 8},
    'source_refs': ['crates/mesh-specialize/src/kernels/cuda/resident_model_bench/stream_profile.rs:3-9,22,80-91', 'crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs:124-160,239,245-246', 'crates/mesh-specialize/src/kernels/cuda/launch_profile.rs:13-15,377-433'],
    'bundle_sha256': {'xtask':'acab92e55ffb01ef66c9181a39674bf7c958b56c9bb75784512b650a4e11a8cf','probes.ptx':'f1b02ffbf069f8e6696f0c32bad4cd5e8a426f88027c0f2df8fded0e78646330'},
    'inputs': (out/'input-sha256.txt').read_text().splitlines(),
    'lengths': {},
    'ninfer': {'full_per_op_prefill_profile':'none found', 'historical_source':'crates/mesh-specialize/KNOWLEDGE/findings/ninfer-reference-bench-20261009.md:36-53', 'revision':'d44ab584', 'T2048_us':{'NVFP4_A4_SwiGLU':544.4,'NVFP4_A4_linear_add':304.8,'FP8_A8_linear_add_K6144':198.3,'GDN_input_projection_warm_graph':444.5,'attention_input_projection_warm_graph':395.2,'RMSNorm_D5120':16.4}, 'caveat':'Standalone op benches, not a whole-prefill profile. Linear benches flush L2; input projections use a warm CUDA graph. No matched current 8192/32767 NInfer per-op profile exists. The target uses 2048-row chunks, so compare per-call scale only, not whole-model totals.'},
    'cleanup': json.loads((out/'cleanup.json').read_text()),
    'task_exit': json.loads((out/'task-exit.json').read_text()),
}
md = ['# Current-default target prefill attribution', '', result['method'], '', result['scope'], '', '## Provenance and settings', '', 'GPU0 only; capacity 40960; BF16 KV verified in every raw report; MTP off; eight output tokens. Every MESH_SPECIALIZE_* variable was removed before setting only SPECULATION=off and STREAM_PROFILE=prefill. No decode/verify graph overrides. Inherited CUDA_DISABLE_PERF_BOOST=1 was retained and recorded. The default 2048-row prefill chunks yield four chunks at 8192 and sixteen at 32767, the last containing 2047 rows.', '', 'Verified bundle hashes:', f"- xtask: `{result['bundle_sha256']['xtask']}`", f"- probes.ptx: `{result['bundle_sha256']['probes.ptx']}`", '', 'Input hashes:', *[f'- `{x}`' for x in result['inputs']], '', 'Profiler references:', *[f'- `{x}`' for x in result['source_refs']], '', 'Method reused from KNOWLEDGE/findings/stream-prefill-profile-20261006.md:9-16 and gap-budget-20261013.md:10-12. The old 8192-launch cap is now 65536, so the 32767-token capture completes. Nsight was considered but rejected: it is unavailable on PATH, and synchronized events retain comparability with prior receipts. No NCU or CUDA build was used.', '', 'The script ran under systemd-run --user with MemoryMax=40G, ManagedOOMPreference=avoid, the shared GPU0 flock, and a carrack-runs:prefill-attr observer window. Runtime was 4m53s.', '', '## Ranked per-op tables', '', 'O and FP8 MLP down share a kernel and grid. The receipt cannot split their times by semantic callsite, so they remain one honest row. Fused GEMM/epilogue rows carry both op classes rather than claiming a separate SiLU or residual timing. All launch-shape groups remain in the raw JSON.', '']

for length in (8192, 32767):
    ds = [json.loads((out/f'{length}-rep{i}.json').read_text()) for i in (1,2,3)]
    for d in ds:
        assert d['completed'] and d['prompt_tokens'] == length
        assert d['configured_capacity'] == 40960 and d['fixed_output_tokens'] == 8
        assert d['speculation_mode'] == 'off'
        assert d['execution']['stream_forward']['kv_dtype'] == 'bf16'
        assert d['stream_prefill_profile']['prompt_tokens'] == length
        assert d['warmup'] is not None
    walls = [d['repetitions'][0]['prefill_seconds'] * 1000 for d in ds]
    sums = [d['stream_prefill_profile']['kernels']['total_gpu_ms'] for d in ds]
    profiles = []
    for d in ds:
        p = collections.defaultdict(lambda: {'ms':0., 'count':0, 'shapes':[]})
        for g in d['stream_prefill_profile']['kernels']['groups']:
            key = identity(g)
            p[key]['ms'] += g['total_gpu_ms']
            p[key]['count'] += g['count']
            p[key]['shapes'].append(g)
        profiles.append(p)
    assert all(set(p) == set(profiles[0]) for p in profiles)
    wall = statistics.mean(walls)
    rows = []
    for key in profiles[0]:
        ms = statistics.mean(p[key]['ms'] for p in profiles)
        counts = [p[key]['count'] for p in profiles]
        assert len(set(counts)) == 1
        rows.append({'op':key[0], 'op_class':key[1], 'kernel':key[2], 'total_ms':ms, 'percent_target_prefill':100*ms/wall, 'count':counts[0], 'per_call_us':1000*ms/counts[0], 'samples_ms':[p[key]['ms'] for p in profiles]})
    rows.sort(key=lambda r:-r['total_ms'])
    total = statistics.mean(sums)
    assert abs(sum(r['total_ms'] for r in rows)-total)<1e-6
    hidden = next(r['total_ms'] for r in rows if 'O + FP8' in r['op'])
    a4 = sum(r['total_ms'] for r in rows if r['kernel'].startswith('nvfp4_a4_'))
    # One CTA per SM, equal CTA work, 170 SMs: 320 CTAs use two waves.
    tail = hidden * (1 - 320/(2*170))
    record = {'wall_ms':wall,'wall_samples_ms':walls,'profile_sum_ms':total,'profile_sum_samples_ms':sums,'profile_minus_wall_ms':total-wall,'profile_to_wall_percent':100*total/wall,'launch_count':ds[0]['stream_prefill_profile']['kernels']['launch_count'],'rows':rows,'top5':rows[:5], 'candidate_budget': {'item5_affected_ms':a4,'item5_assumed_10_to_20_percent_reduction_ms':[.1*a4,.2*a4], 'item3_hidden_width_affected_ms':hidden,'item3_idealized_hidden_width_tail_ms':tail,'assumptions':'Item5 10-20% is a sensitivity scenario, not a measured candidate speedup. Item3 idealized 170 SMs, one CTA/SM, uniform CTA duration, two waves for grid320, no split/reduction overhead; cannot prove actual wave cost without a trace.'}}
    result['lengths'][str(length)] = record
    md += [f'### {length} prompt tokens', '', f'Target prefill wall: **{wall:.3f} ms**, samples '+', '.join(f'{x:.3f}' for x in walls)+f' ms. Profile sum: **{total:.3f} ms**, {100*total/wall:.2f}% of wall, difference {total-wall:+.3f} ms. {record["launch_count"]} launches per capture. Numerically within 1% of wall, but not the same timing scope.', '', '| Op/kernel family | Op class | Total ms | % target prefill | Count | Per-call us |', '|---|---|---:|---:|---:|---:|']
    for r in rows:
        md.append(f'| {r["op"]} | {r["op_class"]} | {r["total_ms"]:.3f} | {r["percent_target_prefill"]:.2f} | {r["count"]} | {r["per_call_us"]:.2f} |')
    md += ['', 'Top five: '+ '; '.join(f'{r["op"]} {r["total_ms"]:.2f} ms' for r in rows[:5])+'.', '']

md += ['## Recommendation', '', 'Choose item 5 first. A4 SwiGLU plus linear-add consumes '+ ' / '.join(f'{result["lengths"][str(n)]["candidate_budget"]["item5_affected_ms"]:.2f} ms' for n in (8192,32767)) +' at 8192 / 32767. A hypothetical 10-20% reduction saves '+ ' / '.join('-'.join(f'{x:.2f}' for x in result['lengths'][str(n)]['candidate_budget']['item5_assumed_10_to_20_percent_reduction_ms'])+' ms' for n in (8192,32767)) +'. These are sensitivity estimates, not an established pair-column speedup.', '', 'The current hidden-width FP8 O/down family consumes '+ ' / '.join(f'{result["lengths"][str(n)]["candidate_budget"]["item3_hidden_width_affected_ms"]:.2f} ms' for n in (8192,32767))+'. Its 320-CTA grid has two waves on 170 SMs if shared memory permits one CTA/SM. Perfectly removing wave underfill gives only '+ ' / '.join(f'{result["lengths"][str(n)]["candidate_budget"]["item3_idealized_hidden_width_tail_ms"]:.2f} ms' for n in (8192,32767))+' before split-K overhead. Actual tail-only split-K savings are not measured. This is a scheduling model, not a profiler-derived tail measurement. The broad split-K receipt was negative and changed tokens (KNOWLEDGE/findings/stream-prefill-fp8-splitk-20261010.md:16-29). Other FP8 projection grids also have tails, but no measured or verified policy extends item 3 to all of them. Do not budget their entire GEMM time as split-K savings.', '', 'At 32767, attention is the biggest op by far. Neither item 3 nor item 5 addresses it.', '', '## NInfer comparison', '', 'Full NInfer per-op prefill profile: **none found**. Historical standalone NInfer op numbers exist at 512/2048 rows in KNOWLEDGE/findings/ninfer-reference-bench-20261009.md:36-53, revision d44ab584. The 2048-row numbers are relevant to chunk size, not matched whole-prompt times:', '', '| Op | Current 8192 us/call | Current 32767 us/call | Historical NInfer T2048 us |', '|---|---:|---:|---:|']
for label,k,ref in [('A4 SwiGLU','nvfp4_a4_swiglu_prefill_tma_ldm',544.4),('A4 linear-add','nvfp4_a4_linear_add_prefill_tma_ldm',304.8)]:
    values=[next(r['per_call_us'] for r in result['lengths'][str(n)]['rows'] if r['kernel']==k) for n in (8192,32767)]
    md.append(f'| {label} | {values[0]:.2f} | {values[1]:.2f} | {ref:.1f} |')
md += ['', 'Both current A4 kernels are already slightly faster per call than those historical NInfer numbers. There is no measured A4 parity gap to reclaim at this chunk size; item 5 is recommended for its larger tunable budget, not because a historical 512-row gap still exists. NInfer FP8 A8 linear-add K6144 was 198.3 us, GDN input projection 444.5 us, attention input projection 395.2 us, and RMSNorm D5120 16.4 us at T2048. The current O/down row mixes K6144, K10240, and K17408 work and lacks NInfer fused residual semantics, so a one-to-one comparison would be misleading. Likewise current paired input kernels are not equivalent to NInfer standalone projection benches.', '', '## Cleanup', '', json.dumps(result['cleanup'],indent=2), '', 'task-exit.json reports exit_code=0. The console ends EXIT=0. ninfer-qwen38.service was restored active; battlecity-comfy.service remained inactive because it was inactive at start. Health returned HTTP 200. No local repository changes, builds, git index writes, or pushes.']
(out/'attribution.json').write_text(json.dumps(result,indent=2)+'\n')
(out/'attribution.md').write_text('\n'.join(md)+'\n')
print('\n'.join(md))
