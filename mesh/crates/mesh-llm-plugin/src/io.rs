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

pub async fn bind_side_stream(plugin_id: &str, stream_id: &str) -> Result<LocalListener> {
    #[cfg(unix)]
    {
        // SAFETY: geteuid has no arguments and no preconditions.
        let uid = unsafe { libc::geteuid() };
        let private_dir = Path::new("/tmp").join(format!("mesh-llm-{uid}"));
        let (temp_dir, temp_dir_is_default) = temp_dir_from(std::env::var_os("TMPDIR"));
        bind_side_stream_in(
            &temp_dir,
            temp_dir_is_default,
            &private_dir,
            uid,
            plugin_id,
            stream_id,
        )
    }
    #[cfg(windows)]
    {
        let endpoint = format!(
            r"\\.\pipe\mesh-llm-side-{}-{}",
            sanitize_component(plugin_id),
            sanitize_component(stream_id)
        );
        // The first instance of the name: another account that already made it
        // makes this fail, rather than receive what the host sends here.
        let server = tokio::net::windows::named_pipe::ServerOptions::new()
            .first_pipe_instance(true)
            .create(&endpoint)
            .with_context(|| format!("Failed to create side stream pipe {endpoint}"))?;
        Ok(LocalListener::Pipe(endpoint, server))
    }
}

/// std's default when `$TMPDIR` is unset, except on Apple, where `/tmp` is
/// replaced by the private dir anyway.
#[cfg(unix)]
const DEFAULT_TEMP_DIR: &str = if cfg!(target_os = "android") {
    "/data/local/tmp"
} else {
    "/tmp"
};

/// `$TMPDIR` (`tmpdir`) as a directory, and whether it is the default rather than one
/// the user set. An empty `$TMPDIR` counts as unset: `temp_dir()` would return "",
/// which binds the socket relative to the current directory.
#[cfg(unix)]
fn temp_dir_from(tmpdir: Option<std::ffi::OsString>) -> (PathBuf, bool) {
    match tmpdir {
        Some(dir) if !dir.is_empty() => (PathBuf::from(dir), false),
        // `temp_dir()` knows the platform default only while `$TMPDIR` is unset.
        Some(_) => (PathBuf::from(DEFAULT_TEMP_DIR), true),
        None => (std::env::temp_dir(), true),
    }
}

/// `private_dir` sits in the shared `/tmp`, where another user could plant the
/// socket path. It replaces a *default* `temp_dir` that is `/tmp` itself (Linux
/// without `$TMPDIR`) and is the fallback when `temp_dir` is too long.
///
/// `temp_dir_is_default` says whether `temp_dir` is the platform default rather
/// than a `$TMPDIR` the user set: a directory the user chose is used as is, even
/// when it is `/tmp` or the private dir itself.
#[cfg(unix)]
fn bind_side_stream_in(
    temp_dir: &Path,
    temp_dir_is_default: bool,
    private_dir: &Path,
    uid: u32,
    plugin_id: &str,
    stream_id: &str,
) -> Result<LocalListener> {
    let shared_dir = private_dir
        .parent()
        .with_context(|| format!("Side stream dir {} has no parent", private_dir.display()))?;
    let replaced = temp_dir_is_default && temp_dir == shared_dir;
    let dir = if replaced { private_dir } else { temp_dir };
    let mut path = side_stream_path(dir, private_dir, plugin_id, stream_id)?;
    // A `$TMPDIR` the user chose is used as is, like any other.
    let picked = replaced || path.parent() != Some(dir);
    if picked && path.parent() == Some(private_dir) && !ensure_private_dir(private_dir, uid) {
        // Another user can create the dir first. Binding in /tmp as before is then no
        // worse: they would still have to plant the socket path too.
        let Some(name) = path.file_name() else {
            bail!("Side stream path {} has no file name", path.display());
        };
        path = shared_dir.join(name);
    }
    if path.exists() {
        let _ = std::fs::remove_file(&path);
    }
    let listener = tokio::net::UnixListener::bind(&path)
        .with_context(|| format!("Failed to bind side stream socket {}", path.display()))?;
    Ok(LocalListener::Unix(listener, path))
}

/// macOS temp directories take about 50 of the 103 usable bytes, so a UUID
/// stream id doesn't fit, and sandboxes can make `$TMPDIR` longer still. The
/// host gets the bound path verbatim, so a hashed name or another directory
/// works the same.
#[cfg(unix)]
fn side_stream_path(
    dir: &Path,
    fallback_dir: &Path,
    plugin_id: &str,
    stream_id: &str,
) -> Result<PathBuf> {
    use std::hash::{DefaultHasher, Hash, Hasher};

    let readable = dir.join(format!(
        "mesh-llm-side-{}-{}.sock",
        sanitize_component(plugin_id),
        sanitize_component(stream_id)
    ));
    if socket_path_fits(&readable) {
        return Ok(readable);
    }
    let mut hasher = DefaultHasher::new();
    (plugin_id, stream_id).hash(&mut hasher);
    let name = format!("mesh-llm-side-{:016x}.sock", hasher.finish());
    [dir, fallback_dir]
        .into_iter()
        .map(|dir| dir.join(&name))
        .find(|path| socket_path_fits(path))
        .with_context(|| {
            format!(
                "Side stream socket path {} is too long, and so is {}",
                readable.display(),
                fallback_dir.join(&name).display()
            )
        })
}

/// A per-user directory like tmux's `/tmp/tmux-<uid>`, created on first use.
/// Anything another user could have planted (another owner, any mode but
/// 0700, a symlink or a file) is refused, and so is one we can't bind in.
#[cfg(unix)]
fn ensure_private_dir(dir: &Path, uid: u32) -> bool {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt};

    match std::fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(_) => return false,
    }
    std::fs::symlink_metadata(dir).is_ok_and(|metadata| {
        metadata.is_dir() && metadata.uid() == uid && metadata.mode() & 0o7777 == 0o700
    })
}

/// The same check `UnixListener::bind` runs, so it matches every platform's
/// `sun_path` size.
#[cfg(unix)]
fn socket_path_fits(path: &Path) -> bool {
    std::os::unix::net::SocketAddr::from_pathname(path).is_ok()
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

    /// Too long for the readable name, short enough for the hashed one.
    fn long_dir() -> PathBuf {
        PathBuf::from(format!("/{}", "d".repeat(63)))
    }

    /// Too long even for the hashed name.
    fn too_long_dir() -> PathBuf {
        PathBuf::from(format!("/{}", "d".repeat(99)))
    }

    fn is_hashed(path: &Path) -> bool {
        let name = path.file_name().unwrap().to_str().unwrap();
        name.strip_prefix("mesh-llm-side-")
            .and_then(|rest| rest.strip_suffix(".sock"))
            .is_some_and(|hash| hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
    }

    fn uid() -> u32 {
        // SAFETY: geteuid has no arguments and no preconditions.
        unsafe { libc::geteuid() }
    }

    struct TestDir {
        base: PathBuf,
        path: PathBuf,
    }

    impl TestDir {
        /// A new, empty directory of exactly `len` bytes; removed on drop.
        fn new(len: usize) -> Self {
            // Sandboxed builds can have a long $TMPDIR; /tmp is short. Up to 40
            // bytes, `<base>/p/<hashed name>` still fits macOS's sun_path.
            let (root, _) = temp_dir_from(std::env::var_os("TMPDIR"));
            let root = if root.as_os_str().len() <= 40 {
                root
            } else {
                PathBuf::from("/tmp")
            };
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos();
            // Tests run in parallel and macOS clocks tick in microseconds.
            static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let base = root.join(format!("s{}-{nanos}-{n}", std::process::id()));
            // create_dir fails if it exists, so the drop never removes foreign files.
            std::fs::create_dir(&base).unwrap();
            let path = if len > base.as_os_str().len() + 1 {
                let path = base.join("d".repeat(len - base.as_os_str().len() - 1));
                std::fs::create_dir(&path).unwrap();
                path
            } else {
                base.clone()
            };
            Self { base, path }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    #[test]
    fn short_paths_keep_the_readable_name() {
        let path = side_stream_path(Path::new("/tmp"), Path::new("/f"), "demo", UUID).unwrap();
        assert_eq!(
            path,
            Path::new("/tmp").join(format!("mesh-llm-side-demo-{UUID}.sock"))
        );
    }

    #[test]
    fn long_paths_are_hashed_in_the_same_dir() {
        let dir = long_dir();
        let path = side_stream_path(&dir, Path::new("/f"), "demo", UUID).unwrap();
        assert!(is_hashed(&path), "{}", path.display());
        assert!(socket_path_fits(&path), "{}", path.display());
        assert_eq!(path.parent(), Some(dir.as_path()));
        assert_ne!(
            path,
            side_stream_path(
                &dir,
                Path::new("/f"),
                "demo",
                "0b9f6c1e-3d2a-4c8e-9f71-5a6b7c8d9e10"
            )
            .unwrap()
        );
        assert_ne!(
            path,
            side_stream_path(&dir, Path::new("/f"), "other", UUID).unwrap()
        );
    }

    #[test]
    fn too_long_dirs_fall_back() {
        let path = side_stream_path(&too_long_dir(), Path::new("/f"), "demo", UUID).unwrap();
        assert!(is_hashed(&path), "{}", path.display());
        assert_eq!(path.parent(), Some(Path::new("/f")));
    }

    #[test]
    fn too_long_fallback_is_an_error() {
        let dir = too_long_dir();
        assert!(side_stream_path(&dir, &dir, "demo", UUID).is_err());
    }

    #[tokio::test]
    async fn binds_a_uuid_stream_in_a_long_temp_dir() {
        let dir = TestDir::new(60);
        let unused = TestDir::new(0);
        let listener =
            bind_side_stream_in(&dir.path, true, &unused.path, uid(), "demo", UUID).unwrap();
        let endpoint = PathBuf::from(listener.endpoint());
        assert!(is_hashed(&endpoint));
        assert_eq!(endpoint.parent(), Some(dir.path.as_path()));
    }

    #[tokio::test]
    async fn binds_in_a_private_fallback_when_the_temp_dir_is_too_long() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let fallback = root.path.join("p");
        let listener =
            bind_side_stream_in(&too_long_dir(), false, &fallback, uid(), "demo", UUID).unwrap();
        let endpoint = PathBuf::from(listener.endpoint());
        assert!(is_hashed(&endpoint));
        assert_eq!(endpoint.parent(), Some(fallback.as_path()));
        let mode = std::fs::metadata(&fallback).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    #[test]
    fn a_fallback_dir_open_to_others_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let fallback = root.path.join("shared");
        std::fs::create_dir(&fallback).unwrap();
        std::fs::set_permissions(&fallback, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(!ensure_private_dir(&fallback, uid()));
    }

    #[tokio::test]
    async fn a_refused_fallback_dir_binds_next_to_it() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let fallback = root.path.join("shared");
        std::fs::create_dir(&fallback).unwrap();
        std::fs::set_permissions(&fallback, std::fs::Permissions::from_mode(0o755)).unwrap();
        let listener =
            bind_side_stream_in(&too_long_dir(), false, &fallback, uid(), "demo", UUID).unwrap();
        let endpoint = PathBuf::from(listener.endpoint());
        assert!(is_hashed(&endpoint));
        assert_eq!(endpoint.parent(), Some(root.path.as_path()));
    }

    #[test]
    fn an_empty_tmpdir_counts_as_unset() {
        let (dir, is_default) = temp_dir_from(Some(std::ffi::OsString::new()));
        assert_eq!(dir, Path::new(DEFAULT_TEMP_DIR));
        assert!(is_default);
    }

    #[test]
    fn a_set_tmpdir_is_used_as_is() {
        let (dir, is_default) = temp_dir_from(Some("/var/tmp/x".into()));
        assert_eq!(dir, Path::new("/var/tmp/x"));
        assert!(!is_default);
    }

    #[tokio::test]
    async fn the_default_shared_temp_dir_is_replaced_by_the_private_dir() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let private = root.path.join("p");
        let listener =
            bind_side_stream_in(&root.path, true, &private, uid(), "demo", UUID).unwrap();
        let endpoint = PathBuf::from(listener.endpoint());
        assert_eq!(endpoint.parent(), Some(private.as_path()));
        let mode = std::fs::metadata(&private).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    #[tokio::test]
    async fn a_refused_private_dir_binds_in_the_shared_temp_dir() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let private = root.path.join("p");
        std::fs::create_dir(&private).unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o755)).unwrap();
        let listener =
            bind_side_stream_in(&root.path, true, &private, uid(), "demo", UUID).unwrap();
        // The name that fits in the private dir, so it doesn't depend on $TMPDIR's length.
        let name = side_stream_path(&private, &private, "demo", UUID).unwrap();
        assert_eq!(
            PathBuf::from(listener.endpoint()),
            root.path.join(name.file_name().unwrap())
        );
    }

    #[tokio::test]
    async fn a_temp_dir_the_user_chose_is_used_as_is() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let chosen = root.path.join("p");
        std::fs::create_dir(&chosen).unwrap();
        std::fs::set_permissions(&chosen, std::fs::Permissions::from_mode(0o750)).unwrap();
        let listener = bind_side_stream_in(&chosen, false, &chosen, uid(), "d", "s").unwrap();
        assert_eq!(
            PathBuf::from(listener.endpoint()).parent(),
            Some(chosen.as_path())
        );
    }

    #[tokio::test]
    async fn a_chosen_temp_dir_of_the_shared_one_is_used_as_is() {
        let root = TestDir::new(0);
        let private = root.path.join("p");
        let listener =
            bind_side_stream_in(&root.path, false, &private, uid(), "demo", UUID).unwrap();
        assert_eq!(
            PathBuf::from(listener.endpoint()).parent(),
            Some(root.path.as_path())
        );
        // A directory the user chose is used as is, so the private dir stays out of it.
        assert!(!private.exists());
    }

    #[test]
    fn a_fallback_dir_owned_by_another_user_is_refused() {
        let root = TestDir::new(0);
        let fallback = root.path.join("private");
        assert!(ensure_private_dir(&fallback, uid()));
        assert!(!ensure_private_dir(&fallback, uid().wrapping_add(1)));
    }

    #[test]
    fn a_symlinked_fallback_dir_is_refused() {
        let root = TestDir::new(0);
        let target = root.path.join("target");
        std::fs::create_dir(&target).unwrap();
        let link = root.path.join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(!ensure_private_dir(&link, uid()));
    }

    #[test]
    fn a_private_file_at_the_fallback_path_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let file = root.path.join("file");
        std::fs::write(&file, b"").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert!(!ensure_private_dir(&file, uid()));
    }

    #[test]
    fn a_private_dir_we_cannot_write_to_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let private = root.path.join("p");
        std::fs::create_dir(&private).unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o500)).unwrap();
        assert!(!ensure_private_dir(&private, uid()));
    }

    #[test]
    fn a_private_dir_with_special_bits_is_refused() {
        use std::os::unix::fs::PermissionsExt;

        let root = TestDir::new(0);
        let private = root.path.join("p");
        std::fs::create_dir(&private).unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o1700)).unwrap();
        assert!(!ensure_private_dir(&private, uid()));
    }

    #[test]
    fn the_private_fallback_dir_is_reused() {
        let root = TestDir::new(0);
        let fallback = root.path.join("private");
        assert!(ensure_private_dir(&fallback, uid()));
        assert!(ensure_private_dir(&fallback, uid()));
    }
}
