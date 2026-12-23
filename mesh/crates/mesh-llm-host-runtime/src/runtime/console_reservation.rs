//! Hold the console port from the startup port check until the console serves.
//!
//! Plugins start before the console does, and each gets the console's loopback
//! URL. Holding the port from the check on keeps another process from taking it
//! in between. Until the console serves, a connection is accepted and closed at
//! once, so a caller retries as it would after a refused one.

use std::time::Duration;

use anyhow::{Context, Result};
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

use super::serving_surface::bind_runtime_tcp_listener;
use crate::api::accept_any;

/// How long to wait before accepting again after an accept fails.
const ACCEPT_RETRY: Duration = Duration::from_millis(100);

/// The console's listeners, held until [`ConsoleReservation::hand_over`].
/// Dropping it closes them.
#[derive(Debug)]
pub(super) struct ConsoleReservation {
    port: u16,
    stop: oneshot::Sender<()>,
    task: JoinHandle<Vec<TcpListener>>,
}

impl ConsoleReservation {
    /// Bind `port` as the console will serve it.
    pub(super) async fn reserve(port: u16, listen_all: bool) -> Result<Self> {
        let mut listeners = vec![bind_runtime_tcp_listener(port, listen_all, "Web console").await?];
        // macOS lets another process bind the loopback port beside a wildcard
        // listener and receive its connections, so loopback is held as well.
        if cfg!(target_os = "macos") && listen_all {
            listeners.push(bind_runtime_tcp_listener(port, false, "Web console").await?);
        }
        let (stop, stopped) = oneshot::channel();
        let task = tokio::spawn(close_until_stopped(listeners, stopped));
        Ok(Self { port, stop, task })
    }

    /// Stop closing connections and give the listeners to the console. They
    /// are never closed or bound again on the way.
    pub(super) async fn hand_over(self) -> Result<(u16, Vec<TcpListener>)> {
        let _ = self.stop.send(());
        let listeners = self.task.await.context("console port reservation failed")?;
        Ok((self.port, listeners))
    }
}

/// Close every connection until told to stop, or until the reservation is
/// dropped, which drops the sender. A dropped reservation also leaves nobody
/// to take the listeners, so they close with the task.
async fn close_until_stopped(
    listeners: Vec<TcpListener>,
    mut stopped: oneshot::Receiver<()>,
) -> Vec<TcpListener> {
    loop {
        tokio::select! {
            biased;
            _ = &mut stopped => return listeners,
            accepted = accept_any(&listeners) => {
                if let Err(error) = accepted {
                    tracing::debug!("console port reservation: accept failed: {error}");
                    tokio::time::sleep(ACCEPT_RETRY).await;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    /// A port that was free a moment ago.
    async fn free_port() -> u16 {
        let listener = bind_runtime_tcp_listener(0, false, "port picker")
            .await
            .expect("bind a free port");
        listener.local_addr().expect("local address").port()
    }

    /// Whether another process could take `port` on `address`.
    async fn can_bind(address: &str, port: u16) -> bool {
        TcpListener::bind((address, port)).await.is_ok()
    }

    async fn assert_closed_at_once(port: u16) {
        let mut stream = TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect to the held port");
        let mut buffer = [0u8; 1];
        let read = tokio::time::timeout(Duration::from_secs(30), stream.read(&mut buffer))
            .await
            .expect("the connection must not be left waiting");
        assert!(matches!(read, Ok(0) | Err(_)), "nothing may answer yet");
    }

    #[tokio::test]
    async fn a_reserved_port_cannot_be_bound_again_and_closes_callers() {
        let port = free_port().await;
        let reservation = ConsoleReservation::reserve(port, false)
            .await
            .expect("reserve a free port");

        assert!(!can_bind("127.0.0.1", port).await);
        assert_closed_at_once(port).await;
        drop(reservation);
    }

    #[tokio::test]
    async fn a_port_taken_on_loopback_cannot_be_reserved() {
        let holder = bind_runtime_tcp_listener(0, false, "loopback holder")
            .await
            .expect("bind a free port");
        let port = holder.local_addr().expect("local address").port();

        assert!(ConsoleReservation::reserve(port, false).await.is_err());
    }

    #[tokio::test]
    async fn a_listen_all_reservation_holds_loopback_too() {
        let port = free_port().await;
        let reservation = ConsoleReservation::reserve(port, true)
            .await
            .expect("reserve a free port on every address");

        assert!(!can_bind("127.0.0.1", port).await);
        assert!(!can_bind("0.0.0.0", port).await);
        assert_closed_at_once(port).await;
        drop(reservation);
    }

    /// The wildcard bind succeeds and the loopback one then fails.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn a_listen_all_reservation_fails_when_loopback_is_taken() {
        let holder = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind a loopback holder");
        let port = holder.local_addr().expect("local address").port();

        assert!(ConsoleReservation::reserve(port, true).await.is_err());
        assert!(
            can_bind("0.0.0.0", port).await,
            "the failed reservation must release the wildcard bind"
        );
    }

    #[tokio::test]
    async fn handed_over_listeners_answer_on_every_held_address() {
        let port = free_port().await;
        let reservation = ConsoleReservation::reserve(port, true)
            .await
            .expect("reserve a free port on every address");

        let (held_port, listeners) = reservation.hand_over().await.expect("hand over");
        assert_eq!(held_port, port);
        assert_eq!(
            listeners.len(),
            if cfg!(target_os = "macos") { 2 } else { 1 }
        );
        assert!(!can_bind("127.0.0.1", port).await);

        let mut client = TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect after the hand-over");
        let (mut served, _) = accept_any(&listeners).await.expect("accept");
        served.write_all(b"ok").await.expect("answer");
        let mut answer = [0u8; 2];
        client.read_exact(&mut answer).await.expect("read answer");
        assert_eq!(&answer, b"ok");
    }

    #[tokio::test]
    async fn dropping_a_reservation_frees_the_port() {
        let port = free_port().await;
        let reservation = ConsoleReservation::reserve(port, false)
            .await
            .expect("reserve a free port");
        drop(reservation);

        // The task closes the listener once it sees the reservation gone.
        tokio::time::timeout(Duration::from_secs(30), async {
            while TcpStream::connect(("127.0.0.1", port)).await.is_ok() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("a dropped reservation must free the port");
    }
}
