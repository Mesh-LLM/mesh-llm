//! Recheck placement and leadership before giving up a working local fallback.
use super::super::drain::{
    RETURN_TO_SPLIT_DRAIN_TIMEOUT, drain_for_return, request_return_to_split,
};
use super::{
    RuntimeSliceStagePlan, SplitParticipantExclusion, SplitParticipantSnapshot,
    SplitTopologyCoordinator, SplitTopologyResourceInputs,
    plan_runtime_slice_topology_with_resources, relaunch_electorate, split_elects_another,
    split_participants_meet_minimum, split_peers_keep_their_layers, split_stages_meet_minimum,
};
use anyhow::Result;

impl SplitTopologyCoordinator {
    /// After a local fallback, relaunch the split as soon as the peers that ran
    /// it can carry it again.
    pub(in crate::runtime::local_split) async fn evaluate_return_to_split(
        &mut self,
        reason: &'static str,
    ) -> bool {
        if !self.viable_return(reason).await {
            return true;
        }
        self.return_to_split(reason, self.viable_return(reason))
            .await
    }

    /// Drains the local model and asks for the relaunch if `recheck` still finds
    /// the return viable. Returns whether to keep watching for peers.
    pub(in crate::runtime::local_split) async fn return_to_split(
        &self,
        reason: &'static str,
        recheck: impl std::future::Future<Output = bool>,
    ) -> bool {
        let go_ahead = drain_for_return(
            &self.event_tx,
            &self.model_ref,
            reason,
            RETURN_TO_SPLIT_DRAIN_TIMEOUT,
            recheck,
        )
        .await;
        // Before the request: a split that starts brings its own coordinator,
        // and the runtime loop ends this task without another step.
        let next_stay = self.return_retry.record_return();
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            go_ahead,
            next_stay_secs = next_stay.as_secs(),
            "returning to the split; its peers must hold this long before another return"
        );
        if !go_ahead {
            return true;
        }
        self.return_retry.hold_relaunch_to(&self.active.stages);
        let requested = request_return_to_split(&self.event_tx, reason).await;
        self.keep_watching_after_return_request(reason, requested)
    }

    /// Whether a return to the split can go ahead now: see
    /// [`Self::return_plan_ready`], and a relaunch would elect this node.
    async fn viable_return(&self, reason: &'static str) -> bool {
        let snapshot = self.replan_participants().await;
        self.return_plan_ready(reason, &snapshot)
            && !self
                .relaunch_would_elect_another(reason, &snapshot.excluded)
                .await
    }

    /// Whether `snapshot` carries the split again, each peer with layers it
    /// already ran, and has for as long as [`ReturnRetryGate`] asks.
    ///
    /// [`ReturnRetryGate`]: super::super::ReturnRetryGate
    pub(in crate::runtime::local_split) fn return_plan_ready(
        &self,
        reason: &'static str,
        snapshot: &SplitParticipantSnapshot,
    ) -> bool {
        let possible = self
            .relaunch_stages(reason, snapshot)
            .is_some_and(|planned| {
                split_peers_keep_their_layers(&self.active.stages, &planned, self.node.id())
            });
        let ready = self.return_retry.allows(possible);
        if possible && !ready {
            tracing::debug!(
                model_ref = self.model_ref,
                reason,
                "split peers are back; the return waits until they have held long enough"
            );
        }
        ready
    }

    /// The stages a relaunch would plan over `snapshot`, from the settings the
    /// split first started with. The context and lanes the lost split settled on
    /// can lead to other nodes: the planner prefers a close peer to a longer
    /// context.
    pub(in crate::runtime::local_split) fn relaunch_stages(
        &self,
        reason: &'static str,
        snapshot: &SplitParticipantSnapshot,
    ) -> Option<Vec<RuntimeSliceStagePlan>> {
        if !split_participants_meet_minimum(&snapshot.participants) {
            return None;
        }
        let planned = plan_runtime_slice_topology_with_resources(
            &self.active.topology_id,
            &self.model_ref,
            &self.package,
            &snapshot.participants,
            &snapshot.excluded,
            SplitTopologyResourceInputs {
                pairwise_rtt: Some(snapshot.pairwise_rtt.clone()),
                ..self.topology_resources.clone()
            },
            self.node.id(),
        );
        match planned {
            Ok(planned) => Some(planned.stages).filter(|stages| split_stages_meet_minimum(stages)),
            Err(err) => {
                tracing::debug!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "the split cannot come back with the current peers"
                );
                None
            }
        }
    }

    /// Whether a relaunch would elect another node coordinator. It elects from
    /// the mesh membership, which can hold a peer the inventory snapshot left
    /// out, such as a node with more VRAM that refuses downloads. That peer
    /// would win, this node would stand by, and the working local model would go
    /// offline for a split that may not form. Logs why the local model stays.
    async fn relaunch_would_elect_another(
        &self,
        reason: &'static str,
        excluded: &[SplitParticipantExclusion],
    ) -> bool {
        let membership = crate::runtime::local_package::collect_split_participant_membership(
            &self.node,
            &self.model_ref,
            &self.model_ref,
            self.local_source_required,
        )
        .await;
        let electorate = relaunch_electorate(
            membership.participants,
            excluded,
            self.local_source_required,
        );
        let Some(elected) = split_elects_another(self.node.id(), &electorate) else {
            return false;
        };
        tracing::info!(
            model_ref = self.model_ref,
            reason,
            elected = %elected.fmt_short(),
            "split peers are back, but a relaunch would elect another coordinator; keeping the local model"
        );
        true
    }

    /// Whether to keep coordinating after a return-to-split request.
    fn keep_watching_after_return_request(
        &self,
        reason: &'static str,
        requested: Result<bool>,
    ) -> bool {
        match requested {
            Ok(true) => false,
            Ok(false) => {
                // The relaunch did not start and the model is local again;
                // this coordinator is the only thing watching for peers.
                tracing::info!(
                    model_ref = self.model_ref,
                    reason,
                    "split relaunch did not start; model served locally again, still watching for split peers"
                );
                true
            }
            Err(err) => {
                // Only a runtime loop that has ended fails this request.
                tracing::warn!(
                    model_ref = self.model_ref,
                    reason,
                    error = %err,
                    "failed to publish split relaunch request"
                );
                false
            }
        }
    }
}
