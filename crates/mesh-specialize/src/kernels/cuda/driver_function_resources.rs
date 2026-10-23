//! Resource evidence for CUDA JIT register and spill checks.
use super::{
    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    CU_FUNC_ATTRIBUTE_NUM_REGS, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, Function, FunctionResources,
};
use anyhow::Result;

impl Function<'_, '_> {
    /// Query register, shared-memory, local-memory, and block-thread attributes.
    pub(in crate::kernels::cuda) fn resources(&self) -> Result<FunctionResources> {
        Ok(FunctionResources {
            registers: self.attribute(CU_FUNC_ATTRIBUTE_NUM_REGS, "register count")?,
            static_shared_bytes: self.attribute(
                CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                "static shared-memory size",
            )?,
            local_bytes: self.attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "local-memory size")?,
            max_threads_per_block: self.attribute(
                CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                "maximum threads per block",
            )?,
        })
    }
}
