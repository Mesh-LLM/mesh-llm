//! In-place parameter update of an executable graph from a same-topology capture.

use super::super::{CUDA_SUCCESS, CuResult, check_cuda, load_symbol};
use super::{Graph, GraphExec, ensure_no_capture};
use anyhow::{Result, ensure};
use std::ffi::{c_int, c_void};
use std::ptr;

/// `CUgraphExecUpdateResultInfo` (CUDA 12+): enum result, then two node handles.
#[repr(C)]
struct UpdateResultInfo {
    result: c_int,
    error_node: *mut c_void,
    error_from_node: *mut c_void,
}

/// `CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE`: topology/parameter class mismatch; the
/// executable is unchanged.
const CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE: CuResult = 910;

type CuGraphExecUpdateV2Fn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *mut UpdateResultInfo) -> CuResult;

/// Outcome of an update attempt. A rejected topology leaves the executable valid
/// with its previous parameters; the caller instantiates a fresh executable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super::super) enum Update {
    Applied,
    Rejected { result: i32 },
}

impl GraphExec<'_> {
    /// Copy every node parameter of `graph` into this executable (`cuGraphExecUpdate_v2`).
    ///
    /// # Safety
    /// No launch of this executable may be in flight. Every module and allocation
    /// referenced by `graph` must remain live at a stable address through this
    /// executable's lifetime and every later replay, exactly as for instantiation.
    pub(in super::super::super) unsafe fn update(&self, graph: &Graph<'_>) -> Result<Update> {
        ensure!(
            ptr::eq(self.context, graph.context),
            "CUDA graph update requires a graph from the same context"
        );
        ensure_no_capture("update an executable CUDA graph")?;
        let update: CuGraphExecUpdateV2Fn =
            load_symbol(&self.context.api._library, b"cuGraphExecUpdate_v2\0")?;
        let _current_context = self.context.activate()?;
        let mut info = UpdateResultInfo {
            result: 0,
            error_node: ptr::null_mut(),
            error_from_node: ptr::null_mut(),
        };
        // SAFETY: Both handles are live in the current context; `info` is a writable
        // `CUgraphExecUpdateResultInfo`. The caller guarantees no in-flight launch and
        // retention of every resource captured in `graph`.
        let status = unsafe { update(self.raw, graph.raw, &mut info) };
        if status == CUDA_SUCCESS && info.result == 0 {
            return Ok(Update::Applied);
        }
        if status == CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE {
            tracing::debug!(
                result = info.result,
                error_node = ?info.error_node,
                error_from_node = ?info.error_from_node,
                "cuGraphExecUpdate_v2 rejected the capture"
            );
            return Ok(Update::Rejected {
                result: info.result,
            });
        }
        check_cuda(status, "cuGraphExecUpdate_v2")?;
        Ok(Update::Rejected {
            result: info.result,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::UpdateResultInfo;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn result_info_matches_the_driver_abi_on_64_bit_hosts() {
        assert_eq!(offset_of!(UpdateResultInfo, error_node), 8);
        assert_eq!(offset_of!(UpdateResultInfo, error_from_node), 16);
        assert_eq!(size_of::<UpdateResultInfo>(), 24);
        assert_eq!(align_of::<UpdateResultInfo>(), 8);
    }
}
