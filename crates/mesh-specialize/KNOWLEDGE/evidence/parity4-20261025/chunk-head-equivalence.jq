# Input: one case report. Chunk-head hidden equivalence, fail-closed.
def sha: type=="string" and test("^[0-9a-f]{64}$");
.chunk_head_equivalence as $e |
.all_passed==true and ($e|type)=="object" and
$e.schema=="chunk-head-hidden-equivalence-v1" and
$e.path=="fresh" and $e.chunk_rows==2048 and
$e.arms==["run","skip"] and
$e.run.policy=="run" and $e.skip.policy=="skip" and
$e.run.arm=="run" and $e.skip.arm=="skip" and
($e.run.hidden_sha256|sha) and ($e.skip.hidden_sha256|sha) and
$e.run.hidden_sha256==$e.skip.hidden_sha256 and
$e.run.hidden_rows==$e.prompt_tokens and $e.skip.hidden_rows==$e.prompt_tokens and
$e.run.hidden_bytes==($e.prompt_tokens*10240) and
$e.skip.hidden_bytes==$e.run.hidden_bytes and
$e.exact_equal==true and $e.hidden_extent_equal==true and
$e.hidden_finite==true and $e.chunk_plan_equal==true and
$e.chunk_plan.chunk_count==(($e.prompt_tokens+2047)/2048|floor) and
($e.chunk_plan.row_counts|add)==$e.prompt_tokens and
$e.chunk_plan.first_rows[0]==0 and
($e.chunk_plan.run_head_selection|all)==true and
($e.chunk_plan.skip_head_selection|any)==true and
($e.chunk_plan.skip_head_selection[0:($e.chunk_plan.chunk_count-1)]|any)==false and
($e.chunk_plan.skip_head_selection[-1])==true and
all(.run.continuation,.skip.continuation;.ordinary_ids==.speculative_ids)
