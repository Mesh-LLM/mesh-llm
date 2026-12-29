//! Notice that a peer is gone while it owes an answer another peer could give.
//!
//! A peer that is there acknowledges the request within a round trip, then
//! iroh's ping every 5 s, even when it takes minutes to answer (see
//! `stage_peers`). QUIC alone gives up after 30 s without a datagram, and the
//! heartbeats remove the peer after about 40 s. That patience is right when
//! nobody else has the model: a peer whose network comes back in time still
//! answers.

use super::stage_peers::Silence;
use super::{Node, is_relay_only_connection};
use iroh::endpoint::{Connection, ConnectionError};
use std::{
    io,
    pin::Pin,
    task::{Context, Poll, ready},
    time::Duration,
};
use tokio::io::{AsyncRead, ReadBuf};
use tokio::time::{Interval, MissedTickBehavior};

/// Twice as often as for the peers of a split, so half the silence is enough:
/// 10 s, or 25 s through a relay.
const CHECK_INTERVAL: Duration = Duration::from_millis(500);

/// Watches the connection a request went out on, while its answer is read.
pub(crate) struct AnsweringPeer {
    conn: Connection,
    silence: Silence,
    checks: Interval,
    lost: bool,
}

impl AnsweringPeer {
    pub(crate) fn new(conn: Connection) -> Self {
        Self::checked_every(conn, CHECK_INTERVAL)
    }

    pub(in crate::mesh) fn checked_every(conn: Connection, interval: Duration) -> Self {
        let mut checks = tokio::time::interval(interval);
        // Late checks do not pile up, so neither a slow reader nor a host
        // that slept takes its own pause for the peer's silence.
        checks.set_missed_tick_behavior(MissedTickBehavior::Delay);
        Self {
            conn,
            silence: Silence::default(),
            checks,
            lost: false,
        }
    }

    /// Ready once the peer has been silent for too long.
    fn poll_lost(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        while !self.lost {
            ready!(self.checks.poll_tick(cx));
            let heard = (self.conn.stable_id(), self.conn.stats().udp_rx.datagrams);
            self.lost = self
                .silence
                .is_lost(heard, is_relay_only_connection(&self.conn));
        }
        Poll::Ready(())
    }

    /// Whether the peer went silent: noticed here, or by QUIC first when its
    /// silence began long before the request.
    pub(crate) fn went_silent(&self) -> bool {
        self.lost || matches!(self.conn.close_reason(), Some(ConnectionError::TimedOut))
    }

    /// Remove the peer once it is lost, as failed heartbeats do, so the next
    /// request does not wait for it too. A peer that is back on another
    /// connection stays, and one whose connection timed out is left to the
    /// redial that follows.
    pub(crate) async fn remove_if_lost(&self, node: &Node) {
        if !self.lost {
            return;
        }
        let peer = self.conn.remote_id();
        let current = {
            let state = node.state.lock().await;
            state.peers.contains_key(&peer)
                && state
                    .connections
                    .get(&peer)
                    .is_none_or(|conn| conn.stable_id() == self.conn.stable_id())
        };
        if current {
            tracing::warn!(peer = %peer.fmt_short(), "peer went silent during a request");
            node.handle_peer_death(peer).await;
        }
    }
}

/// The peer's answer. Until its first byte, reading it fails once `peer` is
/// lost. An answer that began is left to QUIC: it can still resume.
pub(crate) struct PeerAnswer<'a, R> {
    recv: &'a mut R,
    peer: Option<&'a mut AnsweringPeer>,
}

impl<'a, R> PeerAnswer<'a, R> {
    pub(crate) fn new(recv: &'a mut R, peer: Option<&'a mut AnsweringPeer>) -> Self {
        Self { recv, peer }
    }

    pub(crate) fn recv(&mut self) -> &mut R {
        self.recv
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for PeerAnswer<'_, R> {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if let Poll::Ready(read) = Pin::new(&mut *this.recv).poll_read(cx, buf) {
            this.peer = None;
            return Poll::Ready(read);
        }
        let Some(peer) = this.peer.as_mut() else {
            return Poll::Pending;
        };
        ready!(peer.poll_lost(cx));
        Poll::Ready(Err(io::Error::new(
            io::ErrorKind::ConnectionAborted,
            "the peer went silent",
        )))
    }
}
