use super::*;
use std::{
    net::TcpListener,
    sync::atomic::{AtomicU64, Ordering},
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "lifecycle-observation-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn overlap_gate_requires_computation_not_the_admission_only_event() {
    assert_eq!(progress(&json!({"choices":[]})).unwrap(), None);
    for processed in [2, 9] {
        assert!(
            progress(&json!({"prompt_progress":{"total":8,"cache":3,"processed":processed}}))
                .is_err()
        );
    }
    let (tx, rx) = mpsc::channel();
    tx.send(Event::Headers(0, "server-a".into())).unwrap();
    tx.send(Event::Progress(0, 8, 3, 3)).unwrap();
    tx.send(Event::Progress(0, 8, 3, 5)).unwrap();
    let mut ids = [String::new(), String::new()];
    let value = gate(
        &rx,
        0,
        true,
        &mut ids,
        Instant::now() + Duration::from_secs(2),
    )
    .unwrap();
    assert_eq!(value["processed"], 5);
    assert_eq!(ids[0], "server-a");
}

#[test]
fn chunked_sse_requires_complete_framing_and_done() {
    let payload = b"data: {\"prompt_progress\":{\"total\":8,\"cache\":0,\"processed\":4}}\n\ndata: [DONE]\n\n";
    let wire = format!(
        "{:x}\r\n{}\r\n0\r\n\r\n",
        payload.len(),
        std::str::from_utf8(payload).unwrap()
    );
    let (tx, rx) = mpsc::channel();
    body(&mut io::Cursor::new(wire), 0, &tx).unwrap();
    assert!(matches!(
        rx.try_recv().unwrap(),
        Event::Progress(0, 8, 0, 4)
    ));
    for bytes in [&b"0\r\n\r\n"[..], &b"8\r\nshort"[..]] {
        assert!(body(&mut io::Cursor::new(bytes), 0, &tx).is_err());
    }
    assert!(
        headers(&mut io::Cursor::new(
            b"HTTP/1.1 429 Too Many Requests\r\n\r\n"
        ))
        .is_err()
    );
}

fn record(id: &str, event: &str, server: &str) -> Value {
    json!({"artifact_type":"ninfer_serve_request_log","schema_version":31,
        "server_instance_id":server,"request":{"http_request_id":id},"event":event})
}

#[test]
fn terminal_records_preserve_missing_cancellation_and_reject_wrong_identity() {
    let ids = vec![json!("a"), json!("b")];
    let a = record("a", "request_error", "s");
    let b = record("b", "request_done", "s");
    let bytes = format!("{a}\n{b}\n");
    let records = correlated(bytes.as_bytes(), &ids).unwrap().unwrap();
    let value = observations(json!({"http_request_ids":ids}), records);
    assert!(value["observations"]["cancelled_outcomes"].is_null());
    assert_eq!(value["result"], "incomplete");
    assert!(correlated(format!("{a}\n{a}\n{b}\n").as_bytes(), &ids).is_err());
    assert!(
        correlated(
            format!("{a}\n{}\n", record("b", "request_done", "other")).as_bytes(),
            &ids
        )
        .is_err()
    );
    assert!(
        correlated(format!("{a}\n{b}").as_bytes(), &ids)
            .unwrap()
            .is_none()
    );
}

fn accept(listener: &TcpListener, deadline: Instant) -> TcpStream {
    wait_readable(listener.as_raw_fd(), deadline).unwrap();
    let stream = listener.accept().unwrap().0;
    stream
        .set_read_timeout(Some(remaining(deadline).unwrap()))
        .unwrap();
    stream
        .set_write_timeout(Some(remaining(deadline).unwrap()))
        .unwrap();
    stream
}

fn consume_request(stream: &TcpStream) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    assert!(
        line(&mut reader)
            .unwrap()
            .starts_with("POST /v1/chat/completions ")
    );
    let mut length = 0;
    loop {
        let header = line(&mut reader).unwrap();
        if header == "\r\n" {
            break;
        }
        if let Some(value) = header.strip_prefix("Content-Length:") {
            length = value.trim().parse::<usize>().unwrap();
        }
    }
    let mut bytes = vec![0; length];
    reader.read_exact(&mut bytes).unwrap();
    let request: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(request["return_progress"], true);
}

fn chunk(stream: &mut TcpStream, value: &str) {
    write!(stream, "{:x}\r\n{value}\r\n", value.len()).unwrap();
}

fn response_headers(stream: &mut TcpStream, id: &str) {
    write!(stream, "HTTP/1.1 200 OK\r\nX-Request-ID: {id}\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n").unwrap();
}

#[test]
fn real_sockets_subscribe_progress_overlap_then_close_only_first_stream() {
    let directory = Directory::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let server = thread::spawn(move || {
        let mut first = accept(&listener, deadline);
        consume_request(&first);
        response_headers(&mut first, "native-a");
        chunk(
            &mut first,
            "data: {\"prompt_progress\":{\"total\":8,\"cache\":0,\"processed\":4}}\n\n",
        );
        let mut second = accept(&listener, deadline);
        consume_request(&second);
        response_headers(&mut second, "native-b");
        chunk(
            &mut second,
            "data: {\"prompt_progress\":{\"total\":8,\"cache\":0,\"processed\":0}}\n\n",
        );
        // Exact EOF is the cancellation signal; no fixed sleeps or timing-luck gate.
        assert_eq!(first.read(&mut [0; 1]).unwrap(), 0);
        chunk(&mut second, "data: [DONE]\n\n");
        second.write_all(b"0\r\n\r\n").unwrap();
    });
    let request = Request {
        address,
        log: directory.0.join("unused"),
        output: directory.0.clone(),
        model: "fixture".into(),
        labels: ["local-a".into(), "local-b".into()],
        prompts: ["first".into(), "second".into()],
        budgets: [32, 2],
        deadline: Duration::from_secs(5),
    };
    let result = cohort(&request, deadline);
    server.join().unwrap();
    let value = result.unwrap();
    assert_eq!(value["http_request_ids"], json!(["native-a", "native-b"]));
    assert_eq!(value["first_committed_progress"]["processed"], 4);
    assert_eq!(value["second_admitted_progress"]["processed"], 0);
    for index in 0..2 {
        assert!(
            !fs::read(directory.0.join(format!("response-{index}.http")))
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn log_subscription_keeps_an_event_delivered_before_wait() {
    let directory = Directory::new();
    let path = directory.0.join("native.jsonl");
    new_file(&path).unwrap();
    let mut watch = LogWatch::new(&path).unwrap();
    let mut writer = OpenOptions::new().append(true).open(&path).unwrap();
    writer.write_all(b"native event\n").unwrap();
    writer.flush().unwrap();
    watch
        .changed(Instant::now() + Duration::from_secs(2))
        .unwrap();
    assert_eq!(fs::read(path).unwrap(), b"native event\n");
}

#[test]
fn run_retains_event_driven_http_and_correlated_terminal_artifacts() {
    let directory = Directory::new();
    let log_path = directory.0.join("native.jsonl");
    let output = directory.0.join("fresh-output");
    let first_prompt = directory.0.join("first.txt");
    let second_prompt = directory.0.join("second.txt");
    let baseline = b"{\"artifact_type\":\"ninfer_serve_request_log\",\"schema_version\":31,\"event\":\"server_start\",\"server_instance_id\":\"fixture-instance\"}\n";
    fs::write(&log_path, baseline).unwrap();
    fs::write(&first_prompt, "first prompt").unwrap();
    fs::write(&second_prompt, "second prompt").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let deadline = Instant::now() + Duration::from_secs(5);
    let server_log = log_path.clone();
    let server = thread::spawn(move || {
        let mut log = OpenOptions::new().append(true).open(server_log).unwrap();
        let mut terminal = |index: u64, id: &str, reason: &str, generated: Vec<u32>| {
            let mut value = record(id, "request_done", "fixture-instance");
            value["timestamp_unix_ms"] = json!(index);
            value["request"]["request_id"] = json!(index);
            value["request"]["model"] = json!("fixture-model");
            value["result"] = json!({"finish_reason":reason,"prompt_tokens":8,
                "completion_tokens":generated.len(),"generated_token_ids":generated,
                "computed_prefill_tokens":8,"prefix_cache_hit_tokens":0,
                "prefix_reuse_path":"root"});
            serde_json::to_writer(&mut log, &value).unwrap();
            log.write_all(b"\n").unwrap();
            log.flush().unwrap();
        };
        // run() subscribes to the existing log before initiating this connection.
        let mut first = accept(&listener, deadline);
        consume_request(&first);
        response_headers(&mut first, "native-run-a");
        chunk(
            &mut first,
            "data: {\"prompt_progress\":{\"total\":8,\"cache\":0,\"processed\":4}}\n\n",
        );
        let mut second = accept(&listener, deadline);
        consume_request(&second);
        response_headers(&mut second, "native-run-b");
        chunk(
            &mut second,
            "data: {\"prompt_progress\":{\"total\":8,\"cache\":0,\"processed\":0}}\n\n",
        );
        assert_eq!(first.read(&mut [0; 1]).unwrap(), 0);
        terminal(1, "native-run-a", "cancelled", Vec::new());
        chunk(&mut second, "data: [DONE]\n\n");
        terminal(2, "native-run-b", "output_limit", vec![7, 8]);
        second.write_all(b"0\r\n\r\n").unwrap();
    });
    assert!(!output.exists());
    let args = [
        "--server-url",
        &url,
        "--log-path",
        log_path.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--model",
        "fixture-model",
        "--first-id",
        "local-run-a",
        "--second-id",
        "local-run-b",
        "--first-prompt",
        first_prompt.to_str().unwrap(),
        "--second-prompt",
        second_prompt.to_str().unwrap(),
        "--first-budget",
        "32",
        "--second-budget",
        "2",
        "--deadline-seconds",
        "5",
    ]
    .map(str::to_owned);
    let result = run(&args);
    server.join().unwrap();
    result.unwrap();
    let report: Value =
        serde_json::from_slice(&fs::read(output.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["completed"], true);
    assert_eq!(report["schema"], "ninfer-external-lifecycle-observation-v1");
    assert_eq!(report["result"], "incomplete");
    assert_eq!(report["log_start_offset"], json!(baseline.len()));
    assert_eq!(
        report["request_labels"],
        json!(["local-run-a", "local-run-b"])
    );
    assert_eq!(
        report["http"]["http_request_ids"],
        json!(["native-run-a", "native-run-b"])
    );
    assert_ne!(report["request_labels"], report["http"]["http_request_ids"]);
    assert_eq!(report["http"]["first_committed_progress"]["processed"], 4);
    assert_eq!(report["http"]["second_admitted_progress"]["processed"], 0);
    assert_eq!(report["observations"]["cancelled_outcomes"], 1);
    assert_eq!(
        report["terminal_results"][0]["result"]["finish_reason"],
        "cancelled"
    );
    assert_eq!(
        report["terminal_results"][1]["result"]["generated_token_ids"],
        json!([7, 8])
    );
    assert_eq!(
        report["terminal_results"][1]["result"]["finish_reason"],
        "output_limit"
    );
    assert_eq!(
        report["terminal_results"][1]["result"]["completion_tokens"],
        2
    );
    assert_eq!(report["incomplete"].as_array().unwrap().len(), 4);
    assert!(report.get("all_passed").is_none());
    let captured = fs::read(output.join("server.jsonl")).unwrap();
    let original = fs::read(&log_path).unwrap();
    assert_eq!(captured, original[baseline.len()..]);
    let records = captured
        .split(|&b| b == b'\n')
        .filter(|line| !line.is_empty())
        .map(|line| serde_json::from_slice::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(report["records"], json!(records));
    assert_eq!(records.len(), 2);
    for index in 0..2 {
        assert_eq!(records[index]["schema_version"], 31);
        assert_eq!(records[index]["event"], "request_done");
        assert_eq!(
            records[index]["request"]["http_request_id"],
            report["http"]["http_request_ids"][index]
        );
        let raw = fs::read(output.join(format!("request-{index}.http"))).unwrap();
        let at = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let body: Value = serde_json::from_slice(&raw[at + 4..]).unwrap();
        assert_eq!(body["model"], "fixture-model");
        assert_eq!(body["max_tokens"], [32, 2][index]);
        assert_eq!(
            body["messages"][0]["content"],
            ["first prompt", "second prompt"][index]
        );
        let headers = std::str::from_utf8(&raw[..at]).unwrap();
        assert!(headers.contains(["local-run-a", "local-run-b"][index]));
        let response = fs::read(output.join(format!("response-{index}.http"))).unwrap();
        assert!(response.starts_with(b"HTTP/1.1 200 OK\r\n"));
        assert!(
            std::str::from_utf8(&response)
                .unwrap()
                .contains(["native-run-a", "native-run-b"][index])
        );
        assert_eq!(response.ends_with(b"0\r\n\r\n"), index == 1);
    }
}
