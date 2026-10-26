# A null draft before draft initialization is part of the boundary schema.
# Preserve that null in the comparison rather than substituting empty state.
def state: {capacity,past,poisoned,
    regions:[.regions[]|{range,data:(.data|{bytes,sha256})}]};
def snapshot: {first,index,phase,rows,hidden:(.hidden|{bytes,sha256}),
    target:(.target|state),
    draft:(if .draft==null then null else (.draft|state) end)};
. as $receipt |
.schema=="prefill-boundary-v2" and .all_passed==true and
(.run.boundaries|length)>0 and (.skip.boundaries|length)>0 and
([.run.boundaries[]|snapshot])==([.skip.boundaries[]|snapshot]) and
all(.run.continuation,.skip.continuation;
    .ordinary_ids==.speculative_ids and
    (.speculative_ids|length)==$receipt.request.output_tokens and
    .stopped==false and .discarded_after_stop==0) and
.execution.canonical_target.enabled==true and
.execution.canonical_target.shared_down_enqueues>0 and
.execution.canonical_target.shared_swiglu_enqueues>0
