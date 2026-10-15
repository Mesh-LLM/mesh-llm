//! Run the CUDA executor's pure arena regressions on non-CUDA development hosts.

#[path = "cuda/stream_forward/fp8_prefill_triple.rs"]
mod fp8_prefill_triple;
#[path = "cuda/stream_forward/plan.rs"]
mod plan;
