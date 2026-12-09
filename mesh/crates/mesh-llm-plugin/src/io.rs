use anyhow::{Context, Result, bail};
use prost::Message;
#[cfg(unix)]
use std::path::{Path, PathBuf};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::{PROTOCOL_VERSION, proto};

pub enum LocalStream {
    /// In-memory pipe to a host that runs this plugin as a task in its own process.
    Memory(tokio::io::DuplexStream),
    #[cfg(unix)]
    Unix(tokio::net::UnixStream),
    #[cfg(windows)]
    PipeClient(tokio::net::windows::named_pipe::NamedPipeClient),
    #[cfg(windows)]
    PipeServer(tokio::net::windows::named_pipe::NamedPipeServer),
}

pub type LocalReadHalf = Box<dyn AsyncRead + Send + Unpin>;
pub type LocalWriteHalf = Box<dyn AsyncWrite + Send + Unpin>;

impl LocalStream {
    pub fn into_split(self) -> (LocalReadHalf, LocalWriteHalf) {
        match self {
            LocalStream::Memory(stream) => {
                let (read, write) = tokio::io::split(stream);
                (Box::new(read), Box::new(write))
            }
            #[cfg(unix)]
            LocalStream::Unix(stream) => {
                let (read, write) = stream.into_split();
                (Box::new(read), Box::new(write))
            }
            #[cfg(windows)]
            LocalStream::PipeClient(stream) => {
                let (read, write) = tokio::io::split(stream);
                (Box::new(read), Box::new(write))
            }
            #[cfg(windows)]
            LocalStream::PipeServer(stream) => {
                let (read, write) = tokio::io::split(stream);
                (Box::new(read), Box::new(write))
            }
        }
    }

    async fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        match self {
            LocalStream::Memory(stream) => stream.write_all(bytes).await?,
            #[cfg(unix)]
            LocalStream::Unix(stream) => stream.write_all(bytes).await?,
            #[cfg(windows)]
            LocalStream::PipeClient(stream) => stream.write_all(bytes).await?,
            #[cfg(windows)]
            LocalStream::PipeServer(stream) => stream.write_all(bytes).await?,
        }
        Ok(())
    }

    async fn read_exact(&mut self, bytes: &mut [u8]) -> Result<()> {
        match self {
            LocalStream::Memory(stream) => {
                let _ = stream.read_exact(bytes).await?;
            }
            #[cfg(unix)]
            LocalStream::Unix(stream) => {
                let _ = stream.read_exact(bytes).await?;
            }
            #[cfg(windows)]
            LocalStream::PipeClient(stream) => {
                let _ = stream.read_exact(bytes).await?;
            }
            #[cfg(windows)]
            LocalStream::PipeServer(stream) => {
                let _ = stream.read_exact(bytes).await?;
            }
        }
        Ok(())
    }

    pub async fn write_all_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.write_all(bytes).await
    }

    pub async fn read_exact_bytes(&mut self, bytes: &mut [u8]) -> Result<()> {
        self.read_exact(bytes).await
    }
}

pub enum LocalListener {
    #[cfg(unix)]
    Unix(tokio::net::UnixListener, PathBuf),
    #[cfg(windows)]
    Pipe(String, tokio::net::windows::named_pipe::NamedPipeServer),
}

impl LocalListener {
    pub async fn accept(self) -> Result<LocalStream> {
        match self {
            #[cfg(unix)]
            LocalListener::Unix(listener, path) => {
                let (stream, _) = listener.accept().await?;
                let _ = std::fs::remove_file(path);
                Ok(LocalStream::Unix(stream))
            }
            #[cfg(windows)]
            LocalListener::Pipe(_name, server) => {
                server.connect().await?;
                Ok(LocalStream::PipeServer(server))
            }
        }
    }

    pub fn endpoint(&self) -> String {
        match self {
            #[cfg(unix)]
            LocalListener::Unix(_, path) => path.display().to_string(),
            #[cfg(windows)]
            LocalListener::Pipe(name, _) => name.clone(),
        }
    }

    pub fn transport_kind(&self) -> i32 {
        #[cfg(unix)]
        {
            proto::StreamTransportKind::StreamUnixSocket as i32
        }
        #[cfg(windows)]
        {
            proto::StreamTransportKind::StreamNamedPipe as i32
        }
    }

    pub fn open_stream_response(
        &self,
        request: &proto::OpenStreamRequest,
    ) -> proto::OpenStreamResponse {
        proto::OpenStreamResponse {
            stream_id: request.stream_id.clone(),
            accepted: true,
            transport_kind: self.transport_kind(),
            endpoint: Some(self.endpoint()),
            token: None,
            expires_at_unix_ms: None,
            message: None,
        }
    }
}

pub async fn connect_from_env() -> Result<LocalStream> {
    let endpoint = std::env::var("MESH_LLM_PLUGIN_ENDPOINT")
        .context("MESH_LLM_PLUGIN_ENDPOINT is not set for plugin process")?;
    let transport =
        std::env::var("MESH_LLM_PLUGIN_TRANSPORT").unwrap_or_else(|_| default_transport().into());

    match transport.as_str() {
        #[cfg(unix)]
        "unix" => Ok(LocalStream::Unix(
            tokio::net::UnixStream::connect(&endpoint).await?,
        )),
        #[cfg(windows)]
        "pipe" => Ok(LocalStream::PipeClient(
            tokio::net::windows::named_pipe::ClientOptions::new().open(&endpoint)?,
        )),
        _ => bail!("Unsupported plugin transport '{transport}'"),
    }
}

pub async fn connect_side_stream(endpoint: &str, transport_kind: i32) -> Result<LocalStream> {
    match proto::StreamTransportKind::try_from(transport_kind)
        .unwrap_or(proto::StreamTransportKind::Unspecified)
    {
        #[cfg(unix)]
        proto::StreamTransportKind::StreamUnixSocket => Ok(LocalStream::Unix(
            tokio::net::UnixStream::connect(endpoint)
                .await
                .with_context(|| format!("Failed to connect side stream socket {endpoint}"))?,
        )),
        #[cfg(windows)]
        proto::StreamTransportKind::StreamNamedPipe => Ok(LocalStream::PipeClient(
            tokio::net::windows::named_pipe::ClientOptions::new()
                .open(endpoint)
                .with_context(|| format!("Failed to connect side stream pipe {endpoint}"))?,
        )),
        _ => bail!("Unsupported side stream transport kind '{transport_kind}'"),
    }
}

/// `sockaddr_un::sun_path` holds 104 bytes on macOS and the BSDs, 108 elsewhere,
/// including the NUL terminator.
#[cfg(unix)]
const MAX_SOCKET_PATH_BYTES: usize = if cfg!(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
)) {
    103
} else {
    107
};

pub async fn bind_side_stream(plugin_id: &str, stream_id: &str) -> Result<LocalListener> {
    #[cfg(unix)]
    {
        bind_side_stream_in(&std::env::temp_dir(), plugin_id, stream_id)
    }
    #[cfg(windows)]
    {
        let endpoint = format!(
            r"\\.\pipe\mesh-llm-side-{}-{}",
            sanitize_component(plugin_id),
            sanitize_component(stream_id)
        );
        let server = tokio::net::windows::named_pipe::ServerOptions::new()
            .create(&endpoint)
            .with_context(|| format!("Failed to create side stream pipe {endpoint}"))?;
        Ok(LocalListener::Pipe(endpoint, server))
    }
}

#[cfg(unix)]
fn bind_side_stream_in(dir: &Path, plugin_id: &str, stream_id: &str) -> Result<LocalListener> {
    let path = side_stream_path(dir, plugin_id, stream_id);
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }
    let listener = tokio::net::UnixListener::bind(&path)
        .with_context(|| format!("Failed to bind side stream socket {}", path.display()))?;
    Ok(LocalListener::Unix(listener, path))
}

/// macOS temp directories take about 50 of the 103 usable bytes, so a UUID
/// stream id doesn't fit. The host gets the bound path verbatim, so a hashed
/// name works the same.
#[cfg(unix)]
fn side_stream_path(dir: &Path, plugin_id: &str, stream_id: &str) -> PathBuf {
    use std::hash::{DefaultHasher, Hash, Hasher};

    let readable = dir.join(format!(
        "mesh-llm-side-{}-{}.sock",
        sanitize_component(plugin_id),
        sanitize_component(stream_id)
    ));
    if readable.as_os_str().len() <= MAX_SOCKET_PATH_BYTES {
        return readable;
    }
    let mut hasher = DefaultHasher::new();
    (plugin_id, stream_id).hash(&mut hasher);
    dir.join(format!("mesh-llm-side-{:016x}.sock", hasher.finish()))
}

pub async fn write_envelope_to<W>(stream: &mut W, envelope: &proto::Envelope) -> Result<()>
where
    W: AsyncWrite + Unpin + ?Sized,
{
    let mut body = Vec::new();
    envelope.encode(&mut body)?;
    stream.write_all(&(body.len() as u32).to_le_bytes()).await?;
    stream.write_all(&body).await?;
    Ok(())
}

pub async fn write_envelope(stream: &mut LocalStream, envelope: &proto::Envelope) -> Result<()> {
    let mut body = Vec::new();
    envelope.encode(&mut body)?;
    stream.write_all(&(body.len() as u32).to_le_bytes()).await?;
    stream.write_all(&body).await?;
    Ok(())
}

pub async fn read_envelope_from<R>(stream: &mut R) -> Result<proto::Envelope>
where
    R: AsyncRead + Unpin + ?Sized,
{
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 16 * 1024 * 1024 {
        bail!("Plugin frame too large");
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).await?;
    Ok(proto::Envelope::decode(body.as_slice())?)
}

pub async fn read_envelope(stream: &mut LocalStream) -> Result<proto::Envelope> {
    let mut len_buf = [0u8; 4];
    stream.read_exact(&mut len_buf).await?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 16 * 1024 * 1024 {
        bail!("Plugin frame too large");
    }
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).await?;
    Ok(proto::Envelope::decode(body.as_slice())?)
}

pub async fn send_channel_message(
    stream: &mut LocalStream,
    plugin_id: &str,
    message: proto::ChannelMessage,
) -> Result<()> {
    write_envelope(
        stream,
        &proto::Envelope {
            protocol_version: PROTOCOL_VERSION,
            plugin_id: plugin_id.to_string(),
            request_id: 0,
            payload: Some(proto::envelope::Payload::ChannelMessage(message)),
        },
    )
    .await
}

pub async fn send_bulk_transfer_message(
    stream: &mut LocalStream,
    plugin_id: &str,
    message: proto::BulkTransferMessage,
) -> Result<()> {
    write_envelope(
        stream,
        &proto::Envelope {
            protocol_version: PROTOCOL_VERSION,
            plugin_id: plugin_id.to_string(),
            request_id: 0,
            payload: Some(proto::envelope::Payload::BulkTransferMessage(message)),
        },
    )
    .await
}

fn default_transport() -> &'static str {
    #[cfg(unix)]
    {
        "unix"
    }
    #[cfg(windows)]
    {
        "pipe"
    }
}

fn sanitize_component(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(all(test, unix))]
mod side_stream_path_tests {
    use super::*;

    const UUID: &str = "0b9f6c1e-3d2a-4c8e-9f71-5a6b7c8d9e0f";

    /// A directory as long as a macOS `$TMPDIR` plus some margin.
    fn long_dir() -> PathBuf {
        PathBuf::from(format!("/{}", "d".repeat(63)))
    }

    fn is_hashed(path: &Path) -> bool {
        let name = path.file_name().unwrap().to_str().unwrap();
        name.strip_prefix("mesh-llm-side-")
            .and_then(|rest| rest.strip_suffix(".sock"))
            .is_some_and(|hash| hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
    }

    #[test]
    fn short_paths_keep_the_readable_name() {
        let path = side_stream_path(Path::new("/tmp"), "demo", UUID);
        assert_eq!(
            path,
            Path::new("/tmp").join(format!("mesh-llm-side-demo-{UUID}.sock"))
        );
    }

    #[test]
    fn long_paths_are_hashed_below_the_limit() {
        let dir = long_dir();
        let path = side_stream_path(&dir, "demo", UUID);
        assert!(is_hashed(&path), "{}", path.display());
        assert!(
            path.as_os_str().len() <= MAX_SOCKET_PATH_BYTES,
            "{}",
            path.display()
        );
        assert_eq!(path.parent(), Some(dir.as_path()));
        assert_ne!(
            path,
            side_stream_path(&dir, "demo", "0b9f6c1e-3d2a-4c8e-9f71-5a6b7c8d9e10")
        );
        assert_ne!(path, side_stream_path(&dir, "other", UUID));
    }

    #[tokio::test]
    async fn binds_a_uuid_stream_in_a_long_temp_dir() {
        // Build a 60-byte dir: too long for the readable name, short enough for
        // the hashed one. Sandboxed builds can have a long $TMPDIR; /tmp is short.
        let root = std::env::temp_dir();
        let root = if root.as_os_str().len() <= 40 {
            root
        } else {
            PathBuf::from("/tmp")
        };
        let base = root.join(format!("s{}", std::process::id()));
        let pad = 60 - base.as_os_str().len() - 1;
        let dir = base.join("d".repeat(pad));
        std::fs::create_dir_all(&dir).unwrap();

        let listener = bind_side_stream_in(&dir, "demo", UUID);

        let _ = std::fs::remove_dir_all(&base);
        let listener = listener.unwrap();
        assert!(is_hashed(Path::new(&listener.endpoint())));
    }
}
