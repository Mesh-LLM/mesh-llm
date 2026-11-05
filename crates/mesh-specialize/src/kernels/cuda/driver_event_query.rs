//! Nonblocking CUDA event completion status, independent of event ownership.

use super::{CuResult, check_cuda};
use anyhow::Result;
use std::task::Poll;

const CUDA_ERROR_NOT_READY: CuResult = 600;

pub(super) fn query_result(result: CuResult) -> Result<Poll<()>> {
    if result == CUDA_ERROR_NOT_READY {
        Ok(Poll::Pending)
    } else {
        check_cuda(result, "cuEventQuery").map(Poll::Ready)
    }
}

#[cfg(test)]
mod tests {
    use super::{CUDA_ERROR_NOT_READY, query_result};
    use std::task::Poll;

    #[test]
    fn success_is_ready() {
        assert_eq!(query_result(0).unwrap(), Poll::Ready(()));
    }

    #[test]
    fn not_ready_remains_pending() {
        assert_eq!(query_result(CUDA_ERROR_NOT_READY).unwrap(), Poll::Pending);
    }

    #[test]
    fn other_cuda_results_are_errors() {
        for result in [1, 2, 700, 999, -1] {
            assert!(query_result(result).is_err());
        }
    }
}
