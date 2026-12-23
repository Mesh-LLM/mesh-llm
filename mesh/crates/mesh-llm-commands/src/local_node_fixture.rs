//! A one-request HTTP server standing in for a running node's console in tests.

use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Serve `body` with `status` to the first request and return the port and a
/// task yielding the request text.
pub(crate) async fn serve_once(status: u16, body: &str) -> (u16, tokio::task::JoinHandle<String>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fixture");
    let port = listener.local_addr().expect("fixture address").port();
    let response = format!(
        "HTTP/1.1 {status} Fixture\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let task = tokio::spawn(async move {
        // Bounded, so a caller that never connects fails the test.
        let (mut stream, _) = tokio::time::timeout(Duration::from_secs(30), listener.accept())
            .await
            .expect("a request within 30 s")
            .expect("accept");
        let mut request = vec![0; 4096];
        let read = stream.read(&mut request).await.expect("read request");
        stream
            .write_all(response.as_bytes())
            .await
            .expect("write response");
        String::from_utf8_lossy(&request[..read]).into_owned()
    });
    (port, task)
}
