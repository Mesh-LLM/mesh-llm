//! The listener local clients reach, by address or as `localhost`.
//!
//! Windows resolves `localhost` to `[::1]` before `127.0.0.1`, and takes about
//! 2 s to give up on a loopback port nobody listens on. A client that tries
//! the addresses in turn, as Python's do, pays that on every connection. On
//! Windows the listener therefore answers on `[::1]` too. Elsewhere the port is
//! refused at once, and the listener stays on IPv4.

use super::exclusive_listener::bind_exclusive_tcp_listener;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};

/// Clones share the sockets, which close with the last of them.
#[derive(Clone)]
pub(crate) struct LocalListener {
    listener: Arc<TcpListener>,
    ipv6_loopback: Option<Arc<TcpListener>>,
}

impl LocalListener {
    /// Listens on `port`, on every IPv4 address with `listen_all` and on
    /// loopback alone without it.
    pub(crate) async fn bind(port: u16, listen_all: bool) -> io::Result<Self> {
        let addr = if listen_all { "0.0.0.0" } else { "127.0.0.1" };
        let listener = bind_exclusive_tcp_listener(&format!("{addr}:{port}")).await?;
        let ipv6_loopback = bind_ipv6_loopback(listener.local_addr()?.port()).await;
        Ok(Self {
            listener: Arc::new(listener),
            ipv6_loopback: ipv6_loopback.map(Arc::new),
        })
    }

    /// Accepts the next connection on either address. Dropping the future
    /// loses no connection.
    pub(crate) async fn accept(&self) -> io::Result<(TcpStream, SocketAddr)> {
        let Some(ipv6_loopback) = &self.ipv6_loopback else {
            return self.listener.accept().await;
        };
        tokio::select! {
            accepted = self.listener.accept() => accepted,
            accepted = ipv6_loopback.accept() => accepted,
        }
    }

    /// The IPv4 listener, whose address every client can use.
    pub(crate) fn ipv4(&self) -> &TcpListener {
        &self.listener
    }
}

#[cfg(test)]
impl From<TcpListener> for LocalListener {
    fn from(listener: TcpListener) -> Self {
        Self {
            listener: Arc::new(listener),
            ipv6_loopback: None,
        }
    }
}

/// The `[::1]` listener to serve beside an IPv4 one on `port`, on Windows only.
///
/// `None` when the port is taken there or the host has no IPv6. The node still
/// serves on IPv4.
pub(crate) async fn bind_ipv6_loopback(port: u16) -> Option<TcpListener> {
    if !cfg!(windows) {
        return None;
    }
    match bind_exclusive_tcp_listener(&format!("[::1]:{port}")).await {
        Ok(listener) => Some(listener),
        Err(error) => {
            match localhost_warning(port, &error) {
                Some(warning) => crate::mesh::emit_mesh_warning(warning),
                None => tracing::debug!(port, %error, "not listening on [::1]"),
            }
            None
        }
    }
}

/// What the user has to know when `[::1]:port` gave `error`. A program that
/// holds it gets the clients of `localhost`, and Windows refuses a port it has
/// set aside, where they wait. `None` for a host without IPv6.
fn localhost_warning(port: u16, error: &io::Error) -> Option<String> {
    matches!(
        error.kind(),
        io::ErrorKind::AddrInUse | io::ErrorKind::PermissionDenied
    )
    .then(|| {
        format!(
            "Cannot listen on [::1]:{port} ({error}). http://localhost:{port} may be slow or \
             reach another program: use http://127.0.0.1:{port} instead."
        )
    })
}

#[cfg(test)]
mod tests {
    use super::LocalListener;
    #[cfg(windows)]
    use super::localhost_warning;

    async fn reaches(listener: &LocalListener, host: &str) -> std::net::SocketAddr {
        let port = listener.ipv4().local_addr().unwrap().port();
        let connect = tokio::net::TcpStream::connect((host, port));
        let both = async { tokio::try_join!(connect, listener.accept()) };
        // Only stops a test that would never end.
        let (client, _) = tokio::time::timeout(std::time::Duration::from_secs(30), both)
            .await
            .expect("the connection was never accepted")
            .expect("connect");
        client.peer_addr().unwrap()
    }

    #[tokio::test]
    async fn answers_on_ipv4_loopback_with_and_without_listen_all() {
        for listen_all in [false, true] {
            let listener = LocalListener::bind(0, listen_all).await.unwrap();
            assert!(listener.ipv4().local_addr().unwrap().is_ipv4());
            assert!(reaches(&listener, "127.0.0.1").await.is_ipv4());
        }
    }

    /// Windows tries `[::1]` first for `localhost`; answering there is what
    /// spares a client the wait for the refusal.
    #[cfg(windows)]
    #[tokio::test]
    async fn answers_on_ipv6_loopback_at_the_same_port_on_windows() {
        if std::net::TcpListener::bind("[::1]:0").is_err() {
            eprintln!("skipped: this host has no IPv6");
            return;
        }
        for listen_all in [false, true] {
            let listener = LocalListener::bind(0, listen_all).await.unwrap();
            assert!(reaches(&listener, "::1").await.is_ipv6());
        }
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn serves_ipv4_when_another_program_holds_the_ipv6_port() {
        let Ok(foreign) = std::net::TcpListener::bind("[::1]:0") else {
            eprintln!("skipped: this host has no IPv6");
            return;
        };
        let port = foreign.local_addr().unwrap().port();
        let listener = LocalListener::bind(port, false).await.unwrap();
        assert!(listener.ipv6_loopback.is_none());
        assert!(reaches(&listener, "127.0.0.1").await.is_ipv4());

        let taken = super::bind_exclusive_tcp_listener(&format!("[::1]:{port}")).await;
        let warning = localhost_warning(port, &taken.unwrap_err()).expect("a warning");
        assert!(warning.contains(&format!("use http://127.0.0.1:{port}")));
        let no_ipv6 = std::io::ErrorKind::AddrNotAvailable.into();
        assert_eq!(localhost_warning(port, &no_ipv6), None);
    }
}
