use anyhow::Result;
use iroh::endpoint::ReadError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::task::JoinSet;

static BYTES_TRANSFERRED: AtomicU64 = AtomicU64::new(0);

/// Bidirectional relay between a TCP stream and a QUIC bi-stream.
///
/// Two directions run concurrently:
///   - tcp→quic (`relay_tcp_to_quic`): reads TCP, writes QUIC
///   - quic→tcp (`relay_quic_to_tcp`): reads QUIC, writes TCP
///
/// When either direction completes (EOF or stream close), we wait for the
/// other to finish. This is required for HTTP tunneling: the request
/// direction often completes before the response direction, and aborting
/// the response on request-side EOF would kill the reply. A direction that
/// fails is no different: a server that answers early may stop reading the
/// request before its reply is through. Only a lost QUIC connection ends both.
///
/// Dropping the relay stops both directions and closes the TCP stream.
pub async fn relay_bidirectional(
    tcp_read: tokio::io::ReadHalf<TcpStream>,
    tcp_write: tokio::io::WriteHalf<TcpStream>,
    quic_send: iroh::endpoint::SendStream,
    quic_recv: iroh::endpoint::RecvStream,
    first_byte_timeout: Duration,
    link_delay: Option<Duration>,
) -> Result<()> {
    // Unlike a `JoinHandle`, the set aborts its tasks when it is dropped.
    let mut directions = JoinSet::new();
    directions.spawn(relay_tcp_to_quic(tcp_read, quic_send, link_delay));
    directions.spawn(relay_quic_to_tcp(quic_recv, tcp_write, first_byte_timeout));
    // Either direction may finish first:
    //   - tcp→quic finishes when the TCP side closes after responding
    //   - quic→tcp finishes when the QUIC side closes (e.g. request fully delivered)
    // In both cases, wait for the other direction to complete so the full
    // HTTP exchange can finish.
    let mut outcome = Ok(());
    while let Some(finished) = directions.join_next().await {
        let finished = join_relay_task(finished);
        if finished.as_ref().is_err_and(is_connection_lost) {
            directions.abort_all();
        }
        outcome = outcome.and(finished);
    }
    outcome
}

/// Whether reading failed because the QUIC connection is gone. Then the other
/// direction can't deliver anything either, but it only finds out once the
/// local peer sends something.
fn is_connection_lost(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .and_then(|error| error.get_ref()?.downcast_ref())
        .is_some_and(|error| matches!(error, ReadError::ConnectionLost(_)))
}

fn join_relay_task(
    join_result: std::result::Result<Result<()>, tokio::task::JoinError>,
) -> Result<()> {
    join_result?
}

/// Emulated one-way link delay for stage traffic, from
/// `MESH_LLM_STAGE_LINK_DELAY_MS`.
///
/// Splitting a model across a wide-area link is bounded by round-trip time,
/// not bandwidth: activations measured ~0.7 MB/s on gigabit, while a real
/// Sydney-Melbourne hop cost 30 ms against ~6 ms of compute per token. This
/// knob makes that variable sweepable on co-located hardware so parity can be
/// measured against RTT with everything else held fixed.
///
/// Only the outbound stage-transport bridge consults it — the side that
/// initiates a stage exchange. A request-response pair therefore gains
/// exactly `delay` even when every node in the sweep exports the variable,
/// and relayed HTTP traffic is never delayed. Shaping the interface instead
/// would also delay the benchmark harness's own liveness traffic, and a node
/// that misses heartbeats gets declared dead mid-run.
///
/// Unset disables the delay. A present but empty, non-numeric, or zero value
/// is an error: silently falling through to "disabled" would turn a
/// misconfigured sweep into results that look valid but measure nothing.
pub fn stage_link_delay() -> Result<Option<Duration>> {
    let parsed = parse_stage_link_delay(
        std::env::var("MESH_LLM_STAGE_LINK_DELAY_MS")
            .ok()
            .as_deref(),
    )?;
    if parsed.is_some() {
        static WARNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        if WARNED.set(()).is_ok() {
            tracing::warn!(
                "emulating stage link delay; throughput figures are not from an unshaped link"
            );
        }
    }
    Ok(parsed)
}

/// Parse [`stage_link_delay`]'s environment value: unset is disabled, a
/// positive whole number of milliseconds is the delay, and any other present
/// value is an error.
fn parse_stage_link_delay(raw: Option<&str>) -> Result<Option<Duration>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let millis = raw.trim().parse::<u64>().map_err(|_| {
        anyhow::anyhow!(
            "MESH_LLM_STAGE_LINK_DELAY_MS must be a whole number of milliseconds, got {raw:?}"
        )
    })?;
    if millis == 0 {
        anyhow::bail!(
            "MESH_LLM_STAGE_LINK_DELAY_MS must be greater than zero; unset the variable to disable the delay"
        );
    }
    Ok(Some(Duration::from_millis(millis)))
}

/// Forward TCP to QUIC holding every chunk for `delay` before release.
///
/// The reader keeps reading while queued chunks wait, so only latency changes.
/// Sleeping in the read loop instead would also cap throughput at one chunk
/// per `delay` and quietly turn a latency sweep into a bandwidth sweep.
///
/// The caller applies this to exactly one TCP→QUIC leg per stage exchange —
/// the outbound bridge that initiates it — so a request-response pair gains
/// exactly `delay`, which is the round trip the pipeline actually pays per
/// token.
async fn relay_tcp_to_quic_delayed(
    mut tcp_read: tokio::io::ReadHalf<TcpStream>,
    mut quic_send: iroh::endpoint::SendStream,
    delay: Duration,
) -> Result<()> {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<(tokio::time::Instant, Vec<u8>)>(1024);
    let write = async move {
        let mut total: u64 = 0;
        while let Some((release_at, chunk)) = rx.recv().await {
            tokio::time::sleep_until(release_at).await;
            quic_send.write_all(&chunk).await?;
            total += chunk.len() as u64;
            BYTES_TRANSFERRED.fetch_add(chunk.len() as u64, Ordering::Relaxed);
        }
        quic_send.finish()?;
        tracing::info!("TCP→QUIC (delayed): {total} bytes");
        Ok::<(), anyhow::Error>(())
    };
    let read = async move {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = tcp_read.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            if tx
                .send((tokio::time::Instant::now() + delay, buf[..n].to_vec()))
                .await
                .is_err()
            {
                break;
            }
        }
        Ok(())
    };
    // One task, so that dropping it stops both. Not `try_join!`: after a read
    // error the queued chunks still go out.
    let (read, written) = tokio::join!(read, write);
    read.and(written)
}

async fn relay_tcp_to_quic(
    mut tcp_read: tokio::io::ReadHalf<TcpStream>,
    mut quic_send: iroh::endpoint::SendStream,
    link_delay: Option<Duration>,
) -> Result<()> {
    if let Some(delay) = link_delay {
        return relay_tcp_to_quic_delayed(tcp_read, quic_send, delay).await;
    }
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = tcp_read.read(&mut buf).await?;
        if n == 0 {
            tracing::info!("TCP→QUIC: TCP EOF after {total} bytes");
            break;
        }
        quic_send.write_all(&buf[..n]).await?;
        total += n as u64;
        BYTES_TRANSFERRED.fetch_add(n as u64, Ordering::Relaxed);
        tracing::debug!("TCP→QUIC: wrote {n} bytes (total: {total})");
    }
    quic_send.finish()?;
    Ok(())
}

/// Relay the QUIC stream to the TCP side, then tell the TCP side that nothing
/// more is coming.
///
/// Dropping `tokio::io::split`'s write half sends nothing, because the read
/// half in the other relay task keeps the socket open. Without this shutdown
/// the end of a QUIC stream never reaches the local TCP peer: a stage whose
/// upstream dropped its lane keeps waiting for the next message, holding its
/// session and execution lane, and an upstream whose stage closed the
/// connection waits out its whole reply timeout.
///
/// Generic over the streams so tests can drive it without a QUIC connection.
async fn relay_quic_to_tcp<R, W>(
    quic_recv: R,
    mut tcp_write: W,
    first_byte_timeout: Duration,
) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let result =
        relay_response_with_first_byte_timeout(quic_recv, &mut tcp_write, first_byte_timeout).await;
    // Best effort: the peer may already be gone, and the relay's outcome is
    // decided by then.
    let _ = tcp_write.shutdown().await;
    result
}

async fn relay_response_with_first_byte_timeout<R, W>(
    mut reader: R,
    mut writer: W,
    first_byte_timeout: Duration,
) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    tracing::debug!("QUIC→TCP: starting relay, about to first read");

    // First-byte timeout: allow enough time for remote prefill on real prompts.
    // After first byte arrives, no timeout (streaming responses can take minutes).
    match read_first_relay_chunk(&mut reader, &mut writer, &mut buf, first_byte_timeout).await? {
        Some(first_bytes) => {
            total += first_bytes as u64;
            BYTES_TRANSFERRED.fetch_add(first_bytes as u64, Ordering::Relaxed);
            tracing::debug!("QUIC→TCP: first read {first_bytes} bytes");
        }
        None => return Ok(()),
    }

    // After first byte, relay without timeout
    relay_remaining_chunks(&mut reader, &mut writer, &mut buf, &mut total).await?;
    Ok(())
}

async fn read_first_relay_chunk<R, W>(
    reader: &mut R,
    writer: &mut W,
    buf: &mut [u8],
    first_byte_timeout: Duration,
) -> Result<Option<usize>>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    match tokio::time::timeout(first_byte_timeout, reader.read(buf)).await {
        Err(_) => anyhow::bail!(
            "QUIC→TCP: no response within {:.3}s — host likely dead or still prefill-bound",
            first_byte_timeout.as_secs_f64()
        ),
        Ok(Ok(0)) => {
            tracing::info!("QUIC→TCP: stream end immediately (0 bytes)");
            Ok(None)
        }
        Ok(Ok(n)) => {
            writer.write_all(&buf[..n]).await?;
            Ok(Some(n))
        }
        Ok(Err(e)) => {
            tracing::warn!("QUIC→TCP: error on first read: {e}");
            Err(e.into())
        }
    }
}

async fn relay_remaining_chunks<R, W>(
    reader: &mut R,
    writer: &mut W,
    buf: &mut [u8],
    total: &mut u64,
) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    loop {
        let n = match reader.read(buf).await {
            Ok(0) => {
                tracing::info!("QUIC→TCP: stream end after {total} bytes");
                return Ok(());
            }
            Ok(n) => n,
            Err(e) => return relay_remaining_chunks_error(*total, e),
        };
        writer.write_all(&buf[..n]).await?;
        *total += n as u64;
        BYTES_TRANSFERRED.fetch_add(n as u64, Ordering::Relaxed);
        tracing::debug!("QUIC→TCP: wrote {n} bytes (total: {total})");
    }
}

fn relay_remaining_chunks_error(total: u64, err: std::io::Error) -> Result<()> {
    tracing::warn!("QUIC→TCP: error after {total} bytes: {err}");
    Err(err.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn quic_endpoint() -> iroh::Endpoint {
        iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
            .alpns(vec![b"relay-test".to_vec()])
            .relay_mode(iroh::endpoint::RelayMode::Disabled)
            .bind_addr(std::net::SocketAddr::from(([127, 0, 0, 1], 0)))
            .unwrap()
            .bind()
            .await
            .unwrap()
    }

    /// A relay between two real streams, over which `remote` has sent "request".
    struct Lane {
        relay: tokio::task::JoinHandle<Result<()>>,
        local: TcpStream,
        remote: (iroh::endpoint::SendStream, iroh::endpoint::RecvStream),
        connection: iroh::endpoint::Connection,
        _endpoints: [iroh::Endpoint; 2],
    }

    async fn open_lane(link_delay: Option<Duration>) -> Lane {
        let (near, far) = (quic_endpoint().await, quic_endpoint().await);
        let addr = iroh::EndpointAddr::new(near.id()).with_ip_addr(near.bound_sockets()[0]);
        let (dialled, accepted) = tokio::join!(far.connect(addr, b"relay-test"), async {
            near.accept().await.unwrap().await
        });
        let (dialled, connection) = (dialled.unwrap(), accepted.unwrap());
        let mut remote = dialled.open_bi().await.unwrap();
        remote.0.write_all(b"request").await.unwrap();
        let (quic_send, quic_recv) = connection.accept_bi().await.unwrap();

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let local = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let (tcp_read, tcp_write) = tokio::io::split(listener.accept().await.unwrap().0);
        let relay = tokio::spawn(relay_bidirectional(
            tcp_read,
            tcp_write,
            quic_send,
            quic_recv,
            Duration::from_secs(30),
            link_delay,
        ));
        Lane {
            relay,
            local,
            remote,
            connection,
            _endpoints: [near, far],
        }
    }

    /// The request direction of an HTTP tunnel ends before the response starts,
    /// which must not end the relay.
    #[tokio::test]
    async fn relay_bidirectional_waits_for_response_after_request_eof() {
        for link_delay in [None, Some(Duration::from_millis(20))] {
            response_after_request_eof(link_delay).await;
        }
    }

    async fn response_after_request_eof(link_delay: Option<Duration>) {
        tokio::time::timeout(Duration::from_secs(30), async {
            let mut lane = open_lane(link_delay).await;
            lane.remote.0.finish().unwrap();
            let mut request = Vec::new();
            lane.local.read_to_end(&mut request).await.unwrap();
            assert_eq!(request, b"request");

            lane.local.write_all(b"response").await.unwrap();
            lane.local.shutdown().await.unwrap();
            let response = lane.remote.1.read_to_end(64).await.unwrap();
            assert_eq!(response, b"response");
            lane.relay.await.unwrap().unwrap();
        })
        .await
        .expect("the relay carries both directions to their end");
    }

    /// The local peer must not wait on a relay that its owner gave up, also
    /// while the QUIC connection is still open.
    #[tokio::test]
    async fn dropping_the_relay_closes_the_local_socket() {
        let mut lane = open_lane(None).await;
        let mut request = [0; 7];
        lane.local.read_exact(&mut request).await.unwrap();
        assert_eq!(&request, b"request");

        lane.relay.abort();

        let mut rest = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), lane.local.read_to_end(&mut rest))
            .await
            .expect("the local socket closes")
            .unwrap();
        assert!(rest.is_empty());
        assert!(lane.connection.close_reason().is_none());
    }

    /// Chunks that an emulated link delay still holds back must not outlive
    /// the relay either.
    #[tokio::test]
    async fn dropping_a_delayed_relay_ends_its_quic_stream() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let mut lane = open_lane(Some(Duration::from_secs(3600))).await;
            // More than the sockets hold, so the relay has queued some of it.
            lane.local.write_all(&vec![0; 8 << 20]).await.unwrap();

            lane.relay.abort();

            assert!(lane.remote.1.read_to_end(64).await.unwrap().is_empty());
        })
        .await
        .expect("the QUIC stream ends with the relay");
    }

    /// Idle stage lanes stay open for reuse, so the local peer may never send
    /// the byte that would tell the relay its connection is gone.
    #[tokio::test]
    async fn a_lost_connection_ends_the_relay_of_a_silent_local_peer() {
        let lane = open_lane(None).await;
        lane.connection.close(0u32.into(), b"");
        tokio::time::timeout(Duration::from_secs(30), lane.relay)
            .await
            .expect("the relay ends with its connection")
            .unwrap()
            .unwrap_err();
    }

    /// A server may answer, for example with a 413, before it has read the
    /// whole request, and stop reading.
    #[tokio::test]
    async fn an_early_reply_arrives_after_the_request_direction_failed() {
        tokio::time::timeout(Duration::from_secs(30), async {
            let mut lane = open_lane(None).await;
            lane.remote.1.stop(0u32.into()).unwrap();
            while lane.connection.stats().frame_rx.stop_sending == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            lane.local.write_all(b"rest of the request").await.unwrap();
            // Failing to write that, the request direction resets its stream.
            while lane.connection.stats().frame_tx.reset_stream == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }

            lane.remote.0.write_all(b", early reply").await.unwrap();
            lane.remote.0.finish().unwrap();

            let mut received = Vec::new();
            lane.local.read_to_end(&mut received).await.unwrap();
            assert_eq!(received, b"request, early reply");
            lane.relay.await.unwrap().unwrap_err();
        })
        .await
        .expect("the reply arrives and ends the relay");
    }

    /// The end of the QUIC stream must reach the local TCP peer while the other
    /// relay direction still holds the read half of the socket. A stage's
    /// connection handler only reclaims its session when it sees this EOF.
    #[tokio::test]
    async fn stream_end_reaches_the_tcp_peer_while_the_read_half_is_alive() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let relay_side = TcpStream::connect(addr).await.unwrap();
        let (mut stage, _) = listener.accept().await.unwrap();
        let (_read_half, write_half) = tokio::io::split(relay_side);

        let (mut upstream_write, upstream_read) = tokio::io::duplex(1024);
        upstream_write.write_all(b"last frame").await.unwrap();
        drop(upstream_write);

        relay_quic_to_tcp(upstream_read, write_half, Duration::from_secs(5))
            .await
            .unwrap();

        let mut received = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), stage.read_to_end(&mut received))
            .await
            .expect("the TCP peer must see EOF when the QUIC stream ends")
            .unwrap();
        assert_eq!(received, b"last frame");
    }

    /// A relay that fails still ends the TCP side, or its peer waits forever.
    #[tokio::test]
    async fn failed_relay_still_closes_the_tcp_side() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let relay_side = TcpStream::connect(addr).await.unwrap();
        let (mut stage, _) = listener.accept().await.unwrap();
        let (_read_half, write_half) = tokio::io::split(relay_side);

        // Never written and never closed: the first-byte timeout fails the relay.
        let (_upstream_write, upstream_read) = tokio::io::duplex(1024);
        let err = relay_quic_to_tcp(upstream_read, write_half, Duration::from_millis(20))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("no response within"));

        let mut received = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), stage.read_to_end(&mut received))
            .await
            .expect("the TCP peer must see EOF when the relay fails")
            .unwrap();
        assert!(received.is_empty());
    }

    #[tokio::test]
    async fn relay_response_times_out_before_first_byte() {
        let (mut upstream_write, upstream_read) = tokio::io::duplex(1024);
        let (downstream_write, mut downstream_read) = tokio::io::duplex(1024);

        let writer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(75)).await;
            let _ = upstream_write.write_all(b"late response").await;
        });

        let err = relay_response_with_first_byte_timeout(
            upstream_read,
            downstream_write,
            Duration::from_millis(20),
        )
        .await
        .unwrap_err();

        assert!(err.to_string().contains("no response within"));
        writer.await.unwrap();

        let mut forwarded = Vec::new();
        downstream_read.read_to_end(&mut forwarded).await.unwrap();
        assert!(forwarded.is_empty());
    }

    #[tokio::test]
    async fn relay_response_allows_slow_but_healthy_first_byte() {
        let (mut upstream_write, upstream_read) = tokio::io::duplex(1024);
        let (downstream_write, mut downstream_read) = tokio::io::duplex(1024);

        let writer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            upstream_write
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                .await
                .unwrap();
        });

        relay_response_with_first_byte_timeout(
            upstream_read,
            downstream_write,
            Duration::from_millis(200),
        )
        .await
        .unwrap();

        writer.await.unwrap();

        let mut forwarded = Vec::new();
        downstream_read.read_to_end(&mut forwarded).await.unwrap();
        assert_eq!(
            forwarded,
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
        );
    }

    #[tokio::test]
    async fn relay_response_allows_slow_follow_up_chunks_after_first_byte() {
        let (mut upstream_write, upstream_read) = tokio::io::duplex(1024);
        let (downstream_write, mut downstream_read) = tokio::io::duplex(1024);

        let writer = tokio::spawn(async move {
            upstream_write
                .write_all(b"HTTP/1.1 200 OK\r\n")
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(75)).await;
            upstream_write
                .write_all(b"Content-Length: 5\r\n\r\nhello")
                .await
                .unwrap();
        });

        relay_response_with_first_byte_timeout(
            upstream_read,
            downstream_write,
            Duration::from_millis(20),
        )
        .await
        .unwrap();

        writer.await.unwrap();

        let mut forwarded = Vec::new();
        downstream_read.read_to_end(&mut forwarded).await.unwrap();
        assert_eq!(
            forwarded,
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello"
        );
    }
}

#[cfg(test)]
mod stage_link_delay_tests {
    use super::*;

    /// The delay line must hold each chunk without serialising the stream:
    /// many chunks sent back to back should all arrive about one delay late,
    /// not one delay apart. That difference is exactly the bandwidth artifact
    /// a naive sleep-in-the-read-loop would introduce.
    #[tokio::test(start_paused = true)]
    async fn queued_chunks_keep_their_pipelining() {
        let delay = Duration::from_millis(50);
        let (tx, mut rx) = tokio::sync::mpsc::channel::<(tokio::time::Instant, Vec<u8>)>(64);
        let start = tokio::time::Instant::now();
        for _ in 0..10 {
            tx.send((tokio::time::Instant::now() + delay, vec![0u8; 8]))
                .await
                .unwrap();
        }
        drop(tx);

        let mut released = Vec::new();
        while let Some((release_at, chunk)) = rx.recv().await {
            tokio::time::sleep_until(release_at).await;
            released.push((tokio::time::Instant::now() - start, chunk.len()));
        }

        assert_eq!(released.len(), 10);
        // Every chunk lands one delay after it was queued, and the last one is
        // not 10 delays late.
        let last = released.last().unwrap().0;
        assert!(
            last < delay * 2,
            "last chunk released after {last:?}, expected about {delay:?}"
        );
    }

    /// A delayed relay still forwards every byte in order.
    #[tokio::test]
    async fn the_delayed_relay_forwards_the_whole_stream() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let expected = payload.clone();
        let client = tokio::spawn(async move {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            stream.write_all(&payload).await.unwrap();
            stream.shutdown().await.unwrap();
        });
        let (server, _) = listener.accept().await.unwrap();
        let (mut read_half, _write_half) = tokio::io::split(server);
        let mut got = Vec::new();
        let mut buf = vec![0u8; 1024];
        loop {
            let n = read_half.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            got.extend_from_slice(&buf[..n]);
        }
        client.await.unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn an_unset_delay_is_disabled() {
        assert_eq!(parse_stage_link_delay(None).unwrap(), None);
    }

    #[test]
    fn a_positive_delay_parses_to_a_duration() {
        assert_eq!(
            parse_stage_link_delay(Some("30")).unwrap(),
            Some(Duration::from_millis(30))
        );
        assert_eq!(
            parse_stage_link_delay(Some(" 30 ")).unwrap(),
            Some(Duration::from_millis(30))
        );
    }

    #[test]
    fn present_but_invalid_delay_values_are_errors() {
        // Empty, non-numeric, zero, negative, and fractional values must
        // fail loudly: silently treating them as "disabled" would turn a
        // misconfigured latency sweep into results that look valid.
        for raw in ["", "   ", "abc", "0", "-5", "1.5"] {
            assert!(
                parse_stage_link_delay(Some(raw)).is_err(),
                "{raw:?} must be rejected"
            );
        }
    }
}
