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
use crate::network::local_listener::bind_ipv6_loopback;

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
        let first = bind_runtime_tcp_listener(port, listen_all, "Web console").await?;
        // Port 0 gets its number from this bind.
        let port = first
            .local_addr()
            .context("console port reservation")?
            .port();
        let mut listeners = vec![first];
        // macOS lets another process bind the loopback port beside a wildcard
        // listener and receive its connections, so loopback is held as well.
        if cfg!(target_os = "macos") && listen_all {
            listeners.push(bind_runtime_tcp_listener(port, false, "Web console").await?);
        }
        listeners.extend(bind_ipv6_loopback(port).await);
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
    let mut turn = 0;
    loop {
        tokio::select! {
            biased;
            _ = &mut stopped => return listeners,
            accepted = accept_any(&listeners, &mut turn) => {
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

    /// Whether another process could take `port` on `address`.
    async fn can_bind(address: &str, port: u16) -> bool {
        TcpListener::bind((address, port)).await.is_ok()
    }

    /// A reservation on a port the OS picks, so no other test can take it
    /// between choosing and binding.
    async fn reserve_any(listen_all: bool) -> (ConsoleReservation, u16) {
        let reservation = ConsoleReservation::reserve(0, listen_all)
            .await
            .expect("reserve a free port");
        let port = reservation.port;
        (reservation, port)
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
        let (reservation, port) = reserve_any(false).await;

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
        let (reservation, port) = reserve_any(true).await;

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
        let (reservation, port) = reserve_any(true).await;

        let (held_port, listeners) = reservation.hand_over().await.expect("hand over");
        assert_eq!(held_port, port);
        // Every address, then loopback beside it on macOS. A test machine may
        // have no other address to connect through, so the binds are checked.
        let on_every_address: Vec<bool> = listeners
            .iter()
            .map(|listener| listener.local_addr().expect("held address").ip())
            .filter(std::net::IpAddr::is_ipv4)
            .map(|ip| ip.is_unspecified())
            .collect();
        let expected: &[bool] = if cfg!(target_os = "macos") {
            &[true, false]
        } else {
            &[true]
        };
        assert_eq!(on_every_address, expected);
        assert!(!can_bind("127.0.0.1", port).await);

        let mut client = TcpStream::connect(("127.0.0.1", port))
            .await
            .expect("connect after the hand-over");
        let (mut served, _) = accept_any(&listeners, &mut 0).await.expect("accept");
        served.write_all(b"ok").await.expect("answer");
        let mut answer = [0u8; 2];
        client.read_exact(&mut answer).await.expect("read answer");
        assert_eq!(&answer, b"ok");
    }

    /// `localhost` resolves to `[::1]` first on Windows, so the console holds
    /// and serves its port there as well.
    #[cfg(windows)]
    #[tokio::test]
    async fn a_reservation_holds_and_hands_over_ipv6_loopback_on_windows() {
        if !can_bind("::1", 0).await {
            eprintln!("skipped: this host has no IPv6");
            return;
        }
        for listen_all in [false, true] {
            let (reservation, port) = reserve_any(listen_all).await;
            assert!(!can_bind("::1", port).await);

            let (_, listeners) = reservation.hand_over().await.expect("hand over");
            let connect = TcpStream::connect(("::1", port));
            let mut turn = 0;
            let both = async { tokio::try_join!(connect, accept_any(&listeners, &mut turn)) };
            // Only stops a test that would never end.
            let (client, _) = tokio::time::timeout(Duration::from_secs(30), both)
                .await
                .expect("the connection was never accepted")
                .expect("connect on [::1]");
            assert!(client.peer_addr().expect("peer address").is_ipv6());
        }
    }

    #[tokio::test]
    async fn dropping_a_reservation_frees_the_port() {
        let (reservation, port) = reserve_any(false).await;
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
