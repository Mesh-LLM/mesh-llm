//! Limits on the mesh streams a node serves before a peer is admitted.
//!
//! Gossip streams, and route requests under the open trust policies, are
//! accepted from any peer that connects, because gossip is how a peer gets
//! admitted. Each one spawns a handler that reads a frame of up to 8 MiB, and
//! the transport lets one connection open 1024 streams. A peer that opened
//! every stream and stalled each frame could hold that many handlers and
//! their buffers indefinitely.
//!
//! Each connection may run only a few of these handlers at once, and each
//! frame has to arrive within a deadline. Admitted peers use the same
//! handlers, so the limits apply to them too; ordinary gossip needs one or
//! two at a time.
//!
//! Plugin channel, bulk-transfer and mesh streams come only from admitted
//! peers but would otherwise be unlimited, so they get a separate per-connection
//! limit that cannot take gossip slots. A plugin mesh stream's opening request
//! has the same deadline; channel and bulk frames are the whole payload and are
//! bounded by the limit alone, so a slow link can still deliver a large one.
//!
//! A decoded gossip message can take many times its size, and connections have
//! no limit of their own. [`UnadmittedDecodes`] therefore limits how much gossip
//! from peers that aren't admitted a node has decoded at once, and how many held
//! records it has decoded because a peer named them.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::protocol::{
    MAX_CONTROL_FRAME_BYTES, STREAM_GOSSIP, STREAM_PLUGIN_BULK_TRANSFER, STREAM_PLUGIN_CHANNEL,
    STREAM_PLUGIN_MESH_STREAM, STREAM_ROUTE_REQUEST, read_frame,
};

/// The authenticated endpoint and its connection-specific admission clock.
/// Receiving a stream type or queueing the stream does not count as work.
#[derive(Debug)]
pub(crate) struct HttpCaller {
    pub(crate) remote: iroh::EndpointId,
    pub(crate) activity: Option<tokio::sync::watch::Sender<usize>>,
}

impl From<iroh::EndpointId> for HttpCaller {
    fn from(remote: iroh::EndpointId) -> Self {
        Self {
            remote,
            activity: None,
        }
    }
}

impl HttpCaller {
    /// Hold from accepted headers through the response. Drop covers errors and cancellation.
    pub(crate) fn begin_request(self) -> Option<HttpRequestGuard> {
        let activity = self.activity?;
        activity.send_modify(|active| *active += 1);
        Some(HttpRequestGuard(activity))
    }
}

pub(crate) struct HttpRequestGuard(tokio::sync::watch::Sender<usize>);

impl Drop for HttpRequestGuard {
    fn drop(&mut self) {
        self.0.send_modify(|active| *active -= 1);
    }
}

pub(crate) type HttpTunnel = (
    HttpCaller,
    iroh::endpoint::SendStream,
    iroh::endpoint::RecvStream,
);

/// Gossip and route-request handlers one connection may run at once.
pub(crate) const MAX_PRE_ADMISSION_STREAMS_PER_CONNECTION: usize = 8;
/// Plugin channel, bulk and mesh-stream handlers one connection may run at once.
pub(crate) const MAX_PLUGIN_STREAMS_PER_CONNECTION: usize = 32;
/// How long a peer has to send a gossip or route-request frame.
pub(crate) const PRE_ADMISSION_FRAME_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum concurrent inbound mesh connections this node will accept.
pub(crate) const MAX_INBOUND_CONNECTIONS: usize = 1024;
/// How long an inbound connection may remain open without completing gossip admission.
pub(crate) const INBOUND_ADMISSION_DEADLINE: Duration = Duration::from_secs(30);
/// The largest gossip message that needn't wait for large ones. A node that
/// joins on its own sends a few KiB.
pub(crate) const MAX_SMALL_MESSAGE_BYTES: usize = 64 * 1024;
/// How much small gossip messages may have in total while they're decoded.
const SMALL_MESSAGES_BYTES: usize = 2 * 1024 * 1024;
/// The most that the held records that one frame names may have in total. That's
/// more than a full frame has to say about 2,000 ordinary peers.
pub(crate) const MAX_NAMED_RECORDS_BYTES: usize = MAX_CONTROL_FRAME_BYTES / 2;
/// How many frames may wait at once for the turn of the records that they name.
/// More would hardly tell more, because most name the same peers.
const MAX_WAITING_FRAMES: usize = 64;
/// How long a message from a peer that isn't admitted waits for its turn.
const DECODE_TURN_TIMEOUT: Duration = Duration::from_secs(10);

/// Creates the node-wide permit pool bounding concurrent inbound mesh connections.
pub(crate) fn new_inbound_connection_slots() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(MAX_INBOUND_CONNECTIONS))
}

/// The handler slots of one connection.
pub(crate) struct PreAdmissionSlots {
    control: Arc<Semaphore>,
    plugin: Arc<Semaphore>,
}

/// Whether a stream may start its handler.
pub(crate) enum SlotClaim {
    /// This stream type is not limited.
    Unlimited,
    /// The handler holds the slot until it finishes.
    Granted(OwnedSemaphorePermit),
    /// Every slot is taken; the stream should be refused.
    Full,
}

impl PreAdmissionSlots {
    /// Creates the control and plugin slot pools for one connection.
    pub(crate) fn new() -> Self {
        Self {
            control: Arc::new(Semaphore::new(MAX_PRE_ADMISSION_STREAMS_PER_CONNECTION)),
            plugin: Arc::new(Semaphore::new(MAX_PLUGIN_STREAMS_PER_CONNECTION)),
        }
    }

    /// Claims a slot from the pool matching `stream_type`, if that type is limited.
    pub(crate) fn claim(&self, stream_type: u8) -> SlotClaim {
        let slots = match stream_type {
            STREAM_GOSSIP | STREAM_ROUTE_REQUEST => &self.control,
            STREAM_PLUGIN_CHANNEL | STREAM_PLUGIN_BULK_TRANSFER | STREAM_PLUGIN_MESH_STREAM => {
                &self.plugin
            }
            _ => return SlotClaim::Unlimited,
        };
        match Arc::clone(slots).try_acquire_owned() {
            Ok(permit) => SlotClaim::Granted(permit),
            Err(_) => SlotClaim::Full,
        }
    }
}

/// How many bytes of gossip from peers that aren't admitted a node, with all its
/// memberships, decodes at once: small messages, large ones, and large answers
/// to this node. Large messages and answers each have room for one of the
/// largest size. Answers are apart so that a crowd of strangers can't keep this
/// node from joining a mesh.
///
/// The records that peer indexes name count like one more message, also from
/// admitted peers: a few bytes name a record of any size, and where anyone may
/// join, one small message is enough to be admitted. Half of it is for answers.
pub(crate) struct UnadmittedDecodes {
    small: Arc<Semaphore>,
    large: Arc<Semaphore>,
    large_answer: Arc<Semaphore>,
    named_records: NamedRecordsRoom,
    named_in_answers: NamedRecordsRoom,
}

struct NamedRecordsRoom {
    bytes: Arc<Semaphore>,
    waiting: Semaphore,
}

impl Default for NamedRecordsRoom {
    fn default() -> Self {
        Self {
            bytes: Arc::new(Semaphore::new(MAX_NAMED_RECORDS_BYTES)),
            waiting: Semaphore::new(MAX_WAITING_FRAMES),
        }
    }
}

impl Default for UnadmittedDecodes {
    fn default() -> Self {
        Self {
            small: Arc::new(Semaphore::new(SMALL_MESSAGES_BYTES)),
            large: Arc::new(Semaphore::new(MAX_CONTROL_FRAME_BYTES)),
            large_answer: Arc::new(Semaphore::new(MAX_CONTROL_FRAME_BYTES)),
            named_records: NamedRecordsRoom::default(),
            named_in_answers: NamedRecordsRoom::default(),
        }
    }
}

impl UnadmittedDecodes {
    /// Waits for the turn of a message of `bytes`. Hold the permit until the
    /// decoded message and its converted copy are gone, but never while waiting
    /// for a peer.
    pub(crate) async fn claim(&self, bytes: usize, answer: bool) -> Result<OwnedSemaphorePermit> {
        let room = if bytes <= MAX_SMALL_MESSAGE_BYTES {
            &self.small
        } else if answer {
            &self.large_answer
        } else {
            &self.large
        };
        Self::turn(room, bytes).await
    }

    fn room_for_named_records(&self, answer: bool) -> &NamedRecordsRoom {
        if answer {
            &self.named_in_answers
        } else {
            &self.named_records
        }
    }

    /// The turn of held records of `bytes` in total that a peer named, if that
    /// is now.
    pub(crate) fn try_claim_named_records(
        &self,
        bytes: usize,
        answer: bool,
    ) -> Option<OwnedSemaphorePermit> {
        let room = Arc::clone(&self.room_for_named_records(answer).bytes);
        room.try_acquire_many_owned(bytes as u32).ok()
    }

    /// Waits for that turn, unless too many wait already. No exchange may wait
    /// with it.
    pub(crate) async fn claim_named_records(
        &self,
        bytes: usize,
        answer: bool,
    ) -> Result<OwnedSemaphorePermit> {
        let room = self.room_for_named_records(answer);
        let _waiting = room.waiting.try_acquire()?;
        Self::turn(&room.bytes, bytes).await
    }

    async fn turn(room: &Arc<Semaphore>, bytes: usize) -> Result<OwnedSemaphorePermit> {
        let turn = Arc::clone(room).acquire_many_owned(bytes as u32);
        tokio::time::timeout(DECODE_TURN_TIMEOUT, turn)
            .await
            .map_err(|_| anyhow::anyhow!("too much gossip to decode at once"))?
            .map_err(Into::into)
    }

    /// The large messages of strangers that have their turn or wait for it.
    #[cfg(test)]
    pub(crate) fn large_claims_for_tests(&self) -> usize {
        Arc::strong_count(&self.large) - 1
    }

    #[cfg(test)]
    pub(crate) fn claim_everything_for_tests(&self) -> [OwnedSemaphorePermit; 3] {
        [&self.small, &self.large, &self.large_answer].map(|room| {
            let all = room.available_permits() as u32;
            Arc::clone(room).try_acquire_many_owned(all).unwrap()
        })
    }
}

/// Reads the frame a gossip, route-request or plugin mesh stream opens with, giving up
/// once the deadline passes.
pub(crate) async fn read_pre_admission_frame<R: tokio::io::AsyncRead + Unpin>(
    reader: &mut R,
) -> Result<Vec<u8>> {
    tokio::time::timeout(
        PRE_ADMISSION_FRAME_TIMEOUT,
        read_frame(reader, MAX_CONTROL_FRAME_BYTES),
    )
    .await
    .map_err(|_| {
        anyhow::anyhow!(
            "frame did not arrive within {} s",
            PRE_ADMISSION_FRAME_TIMEOUT.as_secs()
        )
    })?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{
        STREAM_PLUGIN_BULK_TRANSFER, STREAM_PLUGIN_CHANNEL, STREAM_PLUGIN_MESH_STREAM,
        STREAM_TUNNEL_HTTP,
    };

    #[test]
    fn a_connection_runs_a_bounded_number_of_gossip_and_route_handlers() {
        let slots = PreAdmissionSlots::new();
        let mut held = Vec::new();
        for index in 0..MAX_PRE_ADMISSION_STREAMS_PER_CONNECTION {
            let stream_type = if index % 2 == 0 {
                STREAM_GOSSIP
            } else {
                STREAM_ROUTE_REQUEST
            };
            match slots.claim(stream_type) {
                SlotClaim::Granted(permit) => held.push(permit),
                _ => panic!("slot {index} should be free"),
            }
        }
        assert!(matches!(slots.claim(STREAM_GOSSIP), SlotClaim::Full));
        assert!(matches!(
            slots.claim(STREAM_TUNNEL_HTTP),
            SlotClaim::Unlimited
        ));

        held.pop();
        assert!(matches!(slots.claim(STREAM_GOSSIP), SlotClaim::Granted(_)));
    }

    #[test]
    fn plugin_streams_have_their_own_bounded_slots() {
        let slots = PreAdmissionSlots::new();
        let mut held = Vec::new();
        for index in 0..MAX_PLUGIN_STREAMS_PER_CONNECTION {
            let stream_type = [
                STREAM_PLUGIN_CHANNEL,
                STREAM_PLUGIN_BULK_TRANSFER,
                STREAM_PLUGIN_MESH_STREAM,
            ][index % 3];
            match slots.claim(stream_type) {
                SlotClaim::Granted(permit) => held.push(permit),
                _ => panic!("plugin slot {index} should be free"),
            }
        }
        assert!(matches!(
            slots.claim(STREAM_PLUGIN_MESH_STREAM),
            SlotClaim::Full
        ));
        // Plugin traffic never takes the gossip slots.
        assert!(matches!(slots.claim(STREAM_GOSSIP), SlotClaim::Granted(_)));

        held.pop();
        assert!(matches!(
            slots.claim(STREAM_PLUGIN_CHANNEL),
            SlotClaim::Granted(_)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_frame_is_abandoned_at_the_deadline() {
        // The peer sends a length prefix and then nothing.
        let (mut peer, mut node) = tokio::io::duplex(64);
        tokio::io::AsyncWriteExt::write_all(&mut peer, &1024u32.to_le_bytes())
            .await
            .unwrap();
        let error = read_pre_admission_frame(&mut node).await.unwrap_err();
        assert!(error.to_string().contains("did not arrive"), "{error}");
        drop(peer);
    }

    #[tokio::test]
    async fn many_strangers_stay_under_the_limit() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

        for (bytes, allowed) in [
            (MAX_CONTROL_FRAME_BYTES, 1),
            (MAX_CONTROL_FRAME_BYTES / 8, 8),
            (MAX_SMALL_MESSAGE_BYTES, 32),
        ] {
            let decodes = Arc::new(UnadmittedDecodes::default());
            let (running, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let mut strangers = tokio::task::JoinSet::new();
            for _ in 0..100 {
                let (decodes, running, most) = (decodes.clone(), running.clone(), most.clone());
                strangers.spawn(async move {
                    let _turn = decodes.claim(bytes, false).await.unwrap();
                    most.fetch_max(running.fetch_add(1, SeqCst) + 1, SeqCst);
                    tokio::task::yield_now().await;
                    running.fetch_sub(1, SeqCst);
                });
            }
            while let Some(stranger) = strangers.join_next().await {
                stranger.unwrap();
            }
            assert_eq!(most.load(SeqCst), allowed, "messages of {bytes} bytes");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_large_message_gives_up_and_delays_only_its_own_kind() {
        let decodes = UnadmittedDecodes::default();
        let _turn = decodes.claim(MAX_CONTROL_FRAME_BYTES, false).await.unwrap();
        let start = tokio::time::Instant::now();
        let _small = decodes.claim(MAX_SMALL_MESSAGE_BYTES, false).await.unwrap();
        let _answer = decodes.claim(MAX_CONTROL_FRAME_BYTES, true).await.unwrap();
        assert_eq!(start.elapsed(), Duration::ZERO);

        let refused = decodes.claim(MAX_CONTROL_FRAME_BYTES, false).await;
        assert!(refused.is_err());
        assert_eq!(start.elapsed(), DECODE_TURN_TIMEOUT);
    }
    #[tokio::test(start_paused = true)]
    async fn only_so_many_frames_wait_for_the_records_that_they_name() {
        let decodes = UnadmittedDecodes::default();
        let _all = decodes.try_claim_named_records(MAX_NAMED_RECORDS_BYTES, false);
        let start = tokio::time::Instant::now();
        let waits = (0..MAX_WAITING_FRAMES + 3).map(async |_| {
            assert!(decodes.claim_named_records(1, false).await.is_err());
            start.elapsed()
        });

        let waited = futures_util::future::join_all(waits).await;

        let refused = waited.iter().filter(|waited| waited.is_zero());
        assert_eq!(refused.count(), 3);
        assert!(decodes.claim_named_records(1, true).await.is_ok());
    }
}
