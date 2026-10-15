use crate::kernels::cuda::driver::Context;
use anyhow::Result;

mod guard;
pub(in crate::kernels::cuda) use guard::ChainCompletion;

/// Complete both the legacy draft stream and the independent target fold before
/// releasing request owners. A target-stream fallback cannot prove this boundary.
pub(in crate::kernels::cuda) fn drain_chain_context(context: &Context) -> Result<()> {
    guard::drain_or_exit(|| context.synchronize());
    Ok(())
}
