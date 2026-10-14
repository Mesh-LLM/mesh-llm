# 8K and 32K prefill attribution

Item 1 records target-only eager event attribution from three fresh BF16
processes with MTP off, `MESH_SPECIALIZE_STREAM_PROFILE=prefill`, and capacity
40,960. Raw JSON samples, aggregation output, cleanup/task-exit receipts, the
runner, and console log are retained here.

At 8,192 tokens (650.4 ms wall), the leading costs were A4 SwiGLU 119.6 ms
(18.4%), prompt attention 101.8 ms (15.6%), GDN QKV/Z 97.5 ms (15.0%), A4
linear-add 65.7 ms (10.1%), and FP8 O/down 60.3 ms (9.3%).

At 32,767 tokens (3,711.7 ms wall), prompt attention was 1,557 ms (42%),
followed by A4 SwiGLU 473 ms (12.8%), GDN QKV/Z 387 ms (10.4%), A4
linear-add 259 ms (7.0%), and FP8 O/down 239 ms (6.4%). Item 3's tail-wave
ceiling was 3.5/14.1 ms. A4 per-call costs were already below NInfer
d44ab584 T2048 standalone: SwiGLU 534/528 us versus 544.4 us and linear-add
293/289 us versus 304.8 us. Attention therefore dominates at 32K.

Event attribution is not a graph-on wall-time comparison or a speedup claim.
