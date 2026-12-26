pub(super) fn is_retryable_split_start_failure(message: &str) -> bool {
    split_participants_are_still_converging(message) || split_control_transport_failed(message)
}

fn split_participants_are_still_converging(message: &str) -> bool {
    message.contains("at least two participating nodes")
        || message.contains("at least two stage participants")
        || message.contains("split_capacity_shortfall")
        || message.contains("canonical coordinator")
        || message.contains("coordinator lease was superseded")
        // A node that a topology lock or the config names isn't there yet, or is paused.
        || message.contains("matched 0 eligible nodes")
}

fn split_control_transport_failed(message: &str) -> bool {
    let is_control_operation =
        message.contains("load split stage") || message.contains("stage_control_unreachable");
    let is_transport_failure = message.contains("connection lost")
        || message.contains("stream finished early")
        || message.contains("timeout waiting for stage control response");
    is_control_operation && is_transport_failure
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn superseded_coordinator_lease_is_retryable() {
        // A newer coordinator took the model while this one loaded; the retry
        // finds it elected and stands by instead of failing the launch.
        assert!(is_retryable_split_start_failure(
            "split coordinator lease was superseded before stage 0 of model loaded: stale coordinator term 1 < 2"
        ));
    }

    #[test]
    fn participant_shortage_is_retryable() {
        assert!(is_retryable_split_start_failure(
            "split runtime needs at least two participating nodes for model"
        ));
        assert!(is_retryable_split_start_failure(
            "split runtime needs at least two stage participants"
        ));
    }

    #[test]
    fn transient_capacity_shortfall_is_retryable() {
        assert!(is_retryable_split_start_failure(
            "split_capacity_shortfall: unable to plan split topology: max_placeable_layers_at_evaluated_shape=21/66"
        ));
    }

    #[test]
    fn missing_locked_participant_is_retryable() {
        assert!(is_retryable_split_start_failure(
            "split topology lock stage 3 selector \"worker\" matched 0 eligible nodes; available: local"
        ));
        assert!(is_retryable_split_start_failure(
            "configured topology stage 1 selector matched 0 eligible nodes; available: local"
        ));
    }

    #[test]
    fn canonical_coordinator_mismatch_is_retryable() {
        assert!(is_retryable_split_start_failure(
            "split topology stage 0 node-a does not match canonical coordinator node-b"
        ));
        assert!(is_retryable_split_start_failure(
            "split topology lock stage 0 must be canonical coordinator node-b"
        ));
    }

    #[test]
    fn ambiguous_or_invalid_lock_is_not_retryable() {
        assert!(!is_retryable_split_start_failure(
            "split topology lock stage 3 selector \"worker\" matched 2 eligible nodes"
        ));
        assert!(!is_retryable_split_start_failure(
            "split topology lock manifest abc does not match resolved package manifest def"
        ));
    }

    #[test]
    fn stage_control_transport_failure_is_retryable() {
        assert!(is_retryable_split_start_failure(
            "load split stage stage-1: connection lost: closed"
        ));
        assert!(is_retryable_split_start_failure(
            "load split stage stage-2: stage_control_unreachable: stream finished early"
        ));
        assert!(is_retryable_split_start_failure(
            "load split stage stage-3: timeout waiting for stage control response"
        ));
    }

    #[test]
    fn runtime_or_unrelated_transport_failure_is_not_retryable() {
        assert!(!is_retryable_split_start_failure(
            "load skippy stage 0 runtime: unable to allocate CUDA0 buffer"
        ));
        assert!(!is_retryable_split_start_failure(
            "artifact transfer connection lost: closed"
        ));
    }
}
