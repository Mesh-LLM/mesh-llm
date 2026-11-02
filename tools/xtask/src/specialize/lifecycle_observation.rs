//! External HTTP lifecycle facts; never raw-ID parity or an engine-drain receipt.
use crate::command::{DynResult, print_json};
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write},
    net::{Shutdown, SocketAddr, TcpStream},
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, Sender},
    thread,
    time::{Duration, Instant},
};

#[cfg(test)]
mod tests;

const LIMIT: usize = 32 * 1024 * 1024;
const FLAGS: [&str; 11] = [
    "--server-url",
    "--log-path",
    "--output",
    "--model",
    "--first-id",
    "--second-id",
    "--first-prompt",
    "--second-prompt",
    "--first-budget",
    "--second-budget",
    "--deadline-seconds",
];

struct Request {
    address: SocketAddr,
    log: PathBuf,
    output: PathBuf,
    model: String,
    labels: [String; 2],
    prompts: [String; 2],
    budgets: [u32; 2],
    deadline: Duration,
}

fn parse(args: &[String]) -> DynResult<Request> {
    if args.len() != FLAGS.len() * 2
        || args
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| v[0].as_str())
            .ne(FLAGS)
    {
        return Err(format!("expected ordered arguments: {}", FLAGS.join(" VALUE ")).into());
    }
    let value = |i: usize| args[2 * i + 1].as_str();
    let url = reqwest::Url::parse(value(0))?;
    if url.scheme() != "http"
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err("server URL must be a plain HTTP origin without credentials or path".into());
    }
    let host = url.host_str().ok_or("server URL requires a host")?;
    let ip = host.trim_matches(['[', ']']).parse()?;
    let address = SocketAddr::new(ip, url.port_or_known_default().ok_or("missing port")?);
    if !address.ip().is_loopback() {
        return Err("server URL must use a literal loopback address beside the JSONL log".into());
    }
    let labels = [value(4).to_owned(), value(5).to_owned()];
    if labels[0] == labels[1]
        || labels.iter().any(|id| {
            id.is_empty()
                || id.len() > 128
                || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
    {
        return Err("request IDs must be distinct ASCII alphanumeric/hyphen labels".into());
    }
    let budgets = [value(8).parse()?, value(9).parse()?];
    let seconds: u64 = value(10).parse()?;
    if budgets.contains(&0) || !(1..=1800).contains(&seconds) || value(3).is_empty() {
        return Err("positive output budgets/model and deadline 1..1800 seconds required".into());
    }
    let prompts = [fs::read_to_string(value(6))?, fs::read_to_string(value(7))?];
    if prompts
        .iter()
        .any(|p| p.is_empty() || p.len() > 1024 * 1024)
    {
        return Err("prompt files must contain 1..1048576 UTF-8 bytes".into());
    }
    Ok(Request {
        address,
        log: value(1).into(),
        output: value(2).into(),
        model: value(3).into(),
        labels,
        prompts,
        budgets,
        deadline: Duration::from_secs(seconds),
    })
}

fn new_file(path: &Path) -> io::Result<File> {
    OpenOptions::new().write(true).create_new(true).open(path)
}

fn remaining(deadline: Instant) -> DynResult<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .ok_or_else(|| "lifecycle deadline exceeded".into())
}

#[derive(Debug)]
enum Event {
    Headers(usize, String),
    Progress(usize, u64, u64, u64),
    End(usize),
    Error(usize, String),
}

fn progress(value: &Value) -> DynResult<Option<(u64, u64, u64)>> {
    let Some(p) = value.get("prompt_progress") else {
        return Ok(None);
    };
    let total = p["total"].as_u64().ok_or("missing progress total")?;
    let cache = p["cache"].as_u64().ok_or("missing progress cache")?;
    let processed = p["processed"]
        .as_u64()
        .ok_or("missing progress processed")?;
    if total == 0 || cache > processed || processed > total {
        return Err("invalid cumulative prompt progress".into());
    }
    Ok(Some((total, cache, processed)))
}

struct Wire<R> {
    source: R,
    artifact: File,
    bytes: usize,
}

impl<R: Read> Read for Wire<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = self.source.read(bytes)?;
        self.bytes += count;
        self.artifact.write_all(&bytes[..count])?;
        if self.bytes > LIMIT {
            return Err(io::Error::other("HTTP capture exceeds 32 MiB"));
        }
        Ok(count)
    }
}

fn line(reader: &mut impl BufRead) -> DynResult<String> {
    let mut bytes = Vec::new();
    Read::by_ref(reader)
        .take(1024 * 1024 + 1)
        .read_until(b'\n', &mut bytes)?;
    if bytes.len() > 1024 * 1024 || !bytes.ends_with(b"\n") {
        return Err("truncated or oversized HTTP/SSE line".into());
    }
    Ok(String::from_utf8(bytes)?)
}

fn headers(reader: &mut impl BufRead) -> DynResult<String> {
    let status = line(reader)?;
    if !status.starts_with("HTTP/1.1 200 ") {
        return Err(format!("unexpected HTTP status: {status}").into());
    }
    let mut id = None;
    let mut chunked = false;
    let mut sse = false;
    for _ in 0..128 {
        let header = line(reader)?;
        if header == "\r\n" {
            return match (id, chunked, sse) {
                (Some(id), true, true) => Ok(id),
                _ => Err("requires x-request-id, chunked framing and text/event-stream".into()),
            };
        }
        let (name, value) = header.split_once(':').ok_or("malformed HTTP header")?;
        let value = value.trim();
        if name.eq_ignore_ascii_case("x-request-id") {
            if id.is_some() || value.is_empty() {
                return Err("invalid response request ID".into());
            }
            id = Some(value.to_owned());
        }
        if name.eq_ignore_ascii_case("transfer-encoding") {
            chunked = value.eq_ignore_ascii_case("chunked");
        }
        if name.eq_ignore_ascii_case("content-type") {
            sse = value.starts_with("text/event-stream");
        }
    }
    Err("too many HTTP headers".into())
}

fn sse_frame(frame: &[u8], index: usize, tx: &Sender<Event>) -> DynResult<bool> {
    let text = std::str::from_utf8(frame)?;
    let data = text
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(str::trim_start)
        .collect::<Vec<_>>()
        .join("\n");
    if data.is_empty() {
        return Ok(false);
    }
    if data == "[DONE]" {
        return Ok(true);
    }
    let value: Value = serde_json::from_str(&data)?;
    if value.get("error").is_some() {
        return Err(format!("SSE error: {data}").into());
    }
    if let Some((total, cache, processed)) = progress(&value)? {
        tx.send(Event::Progress(index, total, cache, processed))?;
    }
    Ok(false)
}

fn body(reader: &mut impl BufRead, index: usize, tx: &Sender<Event>) -> DynResult<()> {
    let mut pending = Vec::new();
    let mut done = false;
    loop {
        let size = line(reader)?;
        let count = usize::from_str_radix(
            size.trim().split(';').next().ok_or("missing chunk size")?,
            16,
        )?;
        if count > LIMIT {
            return Err("HTTP chunk exceeds 32 MiB".into());
        }
        if count == 0 {
            if line(reader)? != "\r\n" || !done || !pending.is_empty() {
                return Err("incomplete SSE terminal or unsupported trailers".into());
            }
            return Ok(());
        }
        let mut chunk = vec![0; count];
        reader.read_exact(&mut chunk)?;
        let mut end = [0; 2];
        reader.read_exact(&mut end)?;
        if end != *b"\r\n" {
            return Err("invalid HTTP chunk terminator".into());
        }
        pending.extend_from_slice(&chunk);
        while let Some(at) = pending.windows(2).position(|w| w == b"\n\n") {
            if at > 1024 * 1024 {
                return Err("SSE event exceeds 1 MiB".into());
            }
            let frame = pending.drain(..at + 2).collect::<Vec<_>>();
            done |= sse_frame(&frame, index, tx)?;
        }
        if pending.len() > 1024 * 1024 {
            return Err("SSE event exceeds 1 MiB".into());
        }
    }
}

fn connect(request: &Request, deadline: Instant) -> DynResult<TcpStream> {
    let stream = TcpStream::connect_timeout(&request.address, remaining(deadline)?)?;
    stream.set_read_timeout(Some(remaining(deadline)?))?;
    stream.set_write_timeout(Some(remaining(deadline)?))?;
    Ok(stream)
}

fn send_request(request: &Request, index: usize, stream: &mut TcpStream) -> DynResult<()> {
    let body = serde_json::to_vec(&json!({"model":request.model,
        "messages":[{"role":"user","content":request.prompts[index]}],
        "max_tokens":request.budgets[index],"temperature":0,"stream":true,"return_progress":true}))?;
    // The server assigns its own x-request-id; retain labels but correlate only returned IDs.
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nConnection: close\r\nX-Request-ID: {}\r\nContent-Length: {}\r\n\r\n",
        request.address,
        request.labels[index],
        body.len()
    );
    let mut artifact = new_file(&request.output.join(format!("request-{index}.http")))?;
    artifact.write_all(head.as_bytes())?;
    artifact.write_all(&body)?;
    stream.write_all(head.as_bytes())?;
    stream.write_all(&body)?;
    Ok(())
}

fn observe(stream: TcpStream, artifact: File, index: usize, tx: Sender<Event>) {
    let result = (|| -> DynResult<()> {
        let mut reader = BufReader::new(Wire {
            source: stream,
            artifact,
            bytes: 0,
        });
        tx.send(Event::Headers(index, headers(&mut reader)?))?;
        body(&mut reader, index, &tx)?;
        tx.send(Event::End(index))?;
        Ok(())
    })();
    if let Err(error) = result {
        let _ = tx.send(Event::Error(index, error.to_string()));
    }
}

fn event(rx: &Receiver<Event>, deadline: Instant) -> DynResult<Event> {
    Ok(rx.recv_timeout(remaining(deadline)?)?)
}

fn gate(
    rx: &Receiver<Event>,
    target: usize,
    computed: bool,
    ids: &mut [String; 2],
    deadline: Instant,
) -> DynResult<Value> {
    loop {
        match event(rx, deadline)? {
            Event::Headers(index, id) => ids[index] = id,
            Event::Progress(index, total, cache, processed)
                if index == target && (!computed || processed > cache) =>
            {
                return Ok(json!({"total":total,"cache":cache,"processed":processed}));
            }
            Event::End(0) => {
                return Err("first request finished before overlap/cancellation gate".into());
            }
            Event::Error(_, error) => return Err(error.into()),
            _ => {}
        }
    }
}

fn finish_second(rx: &Receiver<Event>, deadline: Instant) -> DynResult<()> {
    loop {
        match event(rx, deadline)? {
            Event::End(1) => return Ok(()),
            Event::Error(0, _) => {} // Expected transport termination after explicit socket shutdown.
            Event::Error(_, error) => return Err(error.into()),
            _ => {}
        }
    }
}

fn cohort(request: &Request, deadline: Instant) -> DynResult<Value> {
    let (tx, rx) = mpsc::channel();
    let mut first = connect(request, deadline)?;
    let cancel = first.try_clone()?;
    send_request(request, 0, &mut first)?;
    let first_file = new_file(&request.output.join("response-0.http"))?;
    let first_tx = tx.clone();
    let worker = thread::spawn(move || observe(first, first_file, 0, first_tx));
    let result = thread::scope(|scope| -> DynResult<Value> {
        let mut ids = [String::new(), String::new()];
        let first_progress = gate(&rx, 0, true, &mut ids, deadline)?;
        let mut second = connect(request, deadline)?;
        let close_second = second.try_clone()?;
        send_request(request, 1, &mut second)?;
        let second_file = new_file(&request.output.join("response-1.http"))?;
        scope.spawn(move || observe(second, second_file, 1, tx));
        let result = (|| -> DynResult<Value> {
            let admitted = gate(&rx, 1, false, &mut ids, deadline)?;
            cancel.shutdown(Shutdown::Both)?;
            finish_second(&rx, deadline)?;
            if ids.iter().any(String::is_empty) || ids[0] == ids[1] {
                return Err("distinct server-generated correlation IDs required".into());
            }
            Ok(
                json!({"http_request_ids":ids,"first_committed_progress":first_progress,
                "second_admitted_progress":admitted,
                "cancel_trigger":"second admission progress received",
                "ordering_scope":"client observation order, not GPU execution overlap"}),
            )
        })();
        let _ = close_second.shutdown(Shutdown::Both);
        let _ = cancel.shutdown(Shutdown::Both);
        result
    });
    let _ = cancel.shutdown(Shutdown::Both);
    worker.join().map_err(|_| "first HTTP reader panicked")?;
    result
}

fn wait_readable(fd: i32, deadline: Instant) -> DynResult<()> {
    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }
    unsafe extern "C" {
        fn poll(fds: *mut PollFd, count: usize, timeout: i32) -> i32;
    }
    let mut source = PollFd {
        fd,
        events: 1,
        revents: 0,
    };
    let timeout = i32::try_from(remaining(deadline)?.as_millis().max(1))?;
    // SAFETY: Linux poll ABI; one initialized pollfd, borrowed live descriptor, bounded timeout.
    let result = unsafe { poll(&mut source, 1, timeout) };
    if result < 0 {
        return Err(io::Error::last_os_error().into());
    }
    if result == 0 || source.revents & 1 == 0 {
        return Err("notification deadline/error".into());
    }
    Ok(())
}

struct LogWatch {
    notification: File,
}

impl LogWatch {
    fn new(path: &Path) -> DynResult<Self> {
        use std::{
            ffi::CString,
            os::{fd::FromRawFd, unix::ffi::OsStrExt},
        };
        unsafe extern "C" {
            fn inotify_init1(flags: i32) -> i32;
            fn inotify_add_watch(fd: i32, path: *const std::ffi::c_char, mask: u32) -> i32;
        }
        let path = CString::new(path.as_os_str().as_bytes())?;
        // SAFETY: Linux inotify ABI, CLOEXEC, no borrowed memory retained by the syscall.
        let fd = unsafe { inotify_init1(0x80000) };
        if fd < 0 {
            return Err(io::Error::last_os_error().into());
        }
        // SAFETY: Successful init transfers a fresh descriptor to File exactly once.
        let notification = unsafe { File::from_raw_fd(fd) };
        // SAFETY: Owned descriptor and terminated path remain valid; watch writes/invalidation.
        if unsafe { inotify_add_watch(fd, path.as_ptr(), 0x2 | 0x8 | 0x400 | 0x800) } < 0 {
            return Err(io::Error::last_os_error().into());
        }
        Ok(Self { notification })
    }

    fn changed(&mut self, deadline: Instant) -> DynResult<()> {
        wait_readable(self.notification.as_raw_fd(), deadline)?;
        let mut bytes = [0; 4096];
        let count = self.notification.read(&mut bytes)?;
        let mut offset = 0;
        while offset + 16 <= count {
            let mask = u32::from_ne_bytes(bytes[offset + 4..offset + 8].try_into()?);
            if mask & (0x400 | 0x800 | 0x4000 | 0x8000) != 0 {
                return Err("JSONL log rotated, removed or notification coverage lost".into());
            }
            let name = u32::from_ne_bytes(bytes[offset + 12..offset + 16].try_into()?);
            offset += 16 + usize::try_from(name)?;
        }
        Ok(())
    }
}

fn correlated(bytes: &[u8], ids: &[Value]) -> DynResult<Option<Vec<Value>>> {
    let mut records = Vec::new();
    let mut terminal = [false; 2];
    let mut instance = None;
    for line in bytes.split_inclusive(|&b| b == b'\n') {
        if !line.ends_with(b"\n") {
            break;
        }
        let record: Value = serde_json::from_slice(line)?;
        let Some(index) = ids
            .iter()
            .position(|id| *id == record["request"]["http_request_id"])
        else {
            continue;
        };
        if record["artifact_type"] != "ninfer_serve_request_log" || record["schema_version"] != 31 {
            return Err("unexpected correlated JSONL schema".into());
        }
        let server = record["server_instance_id"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("missing server instance")?;
        if instance.as_deref().is_some_and(|prior| prior != server) {
            return Err("cohort crosses server instances".into());
        }
        instance = Some(server.to_owned());
        if matches!(
            record["event"].as_str(),
            Some("request_done" | "request_error" | "request_rejected")
        ) {
            if terminal[index] {
                return Err("duplicate terminal JSONL record".into());
            }
            terminal[index] = true;
        }
        records.push(record);
    }
    Ok(terminal.into_iter().all(|value| value).then_some(records))
}

fn append_log(log: &mut File, captured: &mut File, bytes: &mut Vec<u8>) -> DynResult<()> {
    let mut next = Vec::new();
    Read::by_ref(log)
        .take(u64::try_from(LIMIT - bytes.len() + 1)?)
        .read_to_end(&mut next)?;
    captured.write_all(&next)?;
    bytes.extend(next);
    if bytes.len() > LIMIT {
        return Err("JSONL capture exceeds 32 MiB".into());
    }
    Ok(())
}

fn collect(
    log: &mut File,
    watch: &mut LogWatch,
    ids: &[Value],
    deadline: Instant,
    captured: &mut File,
) -> DynResult<Vec<Value>> {
    let mut bytes = Vec::new();
    loop {
        append_log(log, captured, &mut bytes)?;
        if let Some(records) = correlated(&bytes, ids)? {
            return Ok(records);
        }
        watch.changed(deadline)?;
    }
}

fn observations(http: Value, records: Vec<Value>) -> Value {
    let ids = http["http_request_ids"]
        .as_array()
        .expect("cohort always emits two IDs");
    let terminals = ids
        .iter()
        .map(|id| {
            records
                .iter()
                .find(|r| r["request"]["http_request_id"] == *id && r["event"] == "request_done")
                .cloned()
        })
        .collect::<Vec<_>>();
    let cancelled = terminals[0]
        .as_ref()
        .map(|r| u8::from(r["result"]["finish_reason"] == "cancelled"));
    json!({"schema":"ninfer-external-lifecycle-observation-v1","completed":true,"result":"incomplete",
        "http":http,"records":records,"terminal_results":terminals,
        "observations":{"cancelled_outcomes":cancelled},
        "incomplete":["engine drain completion is not exported","internal DeviceRetired/reader leases",
            "fairness/overload pressure not exercised","transport request_error alone cannot certify cancellation"],
        "scope":"HTTP external lifecycle only; not raw-ID C2 or technique qualification"})
}

pub(super) fn run(args: &[String]) -> DynResult<()> {
    let request = parse(args)?;
    let mut log = File::open(&request.log)?;
    if !log.metadata()?.is_file() {
        return Err("log path must be an existing regular file".into());
    }
    // Subscribe before either request. Already-delivered modifications remain queued in inotify.
    let mut watch = LogWatch::new(&request.log)?;
    let offset = log.seek(SeekFrom::End(0))?;
    fs::create_dir(&request.output)?;
    let mut captured = new_file(&request.output.join("server.jsonl"))?;
    let deadline = Instant::now() + request.deadline;
    let result = match cohort(&request, deadline) {
        Ok(http) => {
            let ids = http["http_request_ids"]
                .as_array()
                .ok_or("missing cohort IDs")?;
            collect(&mut log, &mut watch, ids, deadline, &mut captured)
                .map(|records| observations(http, records))
        }
        Err(error) => {
            append_log(&mut log, &mut captured, &mut Vec::new())?;
            Err(error)
        }
    };
    let failed = result.is_err();
    let mut report = result.unwrap_or_else(|e| json!({"completed":false,"error":e.to_string()}));
    report["log_start_offset"] = json!(offset);
    report["request_labels"] = json!(request.labels);
    serde_json::to_writer_pretty(new_file(&request.output.join("report.json"))?, &report)?;
    print_json(&json!({"output":request.output,"completed":!failed,"result":"incomplete"}))?;
    if failed {
        return Err("lifecycle observation failed; inspect retained artifacts".into());
    }
    Ok(())
}
