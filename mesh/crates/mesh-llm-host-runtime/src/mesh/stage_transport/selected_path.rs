use super::{SelectedPathObservation, SplitStagePathSnapshot};
use iroh::TransportAddr;
use iroh::endpoint::Connection;
use mesh_llm_membership::selected_path::split_stage_path_snapshot_from_observation;
use std::time::Duration;

// Zero denotes a missing sample. Rounding a fast direct path to zero makes
// placement fall back to an older measurement of the entire gossip exchange.
fn observed_rtt_ms(rtt: Duration) -> Option<u32> {
    (!rtt.is_zero()).then(|| rtt.as_millis().clamp(1, u128::from(u32::MAX)) as u32)
}

pub(crate) fn selected_path_observation(conn: &Connection) -> Option<SelectedPathObservation> {
    let path_list = conn.paths();
    for path_info in &path_list {
        if !path_info.is_selected() {
            continue;
        }

        let path_type = if path_info.is_ip() { "direct" } else { "relay" };
        let rtt_ms = observed_rtt_ms(path_info.rtt());
        let observed_direct_remote_addr = match path_info.remote_addr() {
            TransportAddr::Ip(addr) => Some(*addr),
            _ => None,
        };

        return Some(SelectedPathObservation {
            path_type,
            rtt_ms,
            observed_direct_remote_addr,
        });
    }

    None
}

pub(crate) fn split_stage_path_snapshot_from_connection(
    conn: &Connection,
) -> SplitStagePathSnapshot {
    let Some(observation) = selected_path_observation(conn) else {
        return SplitStagePathSnapshot::unknown();
    };
    split_stage_path_snapshot_from_observation(observation)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_path_samples_never_become_missing_rtts() {
        assert_eq!(observed_rtt_ms(Duration::ZERO), None);
        assert_eq!(observed_rtt_ms(Duration::from_nanos(1)), Some(1));
        assert_eq!(observed_rtt_ms(Duration::from_micros(999)), Some(1));
        assert_eq!(observed_rtt_ms(Duration::from_millis(1)), Some(1));
        assert_eq!(observed_rtt_ms(Duration::from_micros(2_999)), Some(2));
        assert_eq!(observed_rtt_ms(Duration::MAX), Some(u32::MAX));
    }
}
