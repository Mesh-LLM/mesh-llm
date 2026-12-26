//! End-to-end ingress tests for domain-specialist routing (`/v1/decisions`
//! pre-routing in `auto`/`mesh`) and `model: "mesh"` dual-answer arbitration
//! with reversed answer order.

use super::tests::test_endpoint_id;
use super::*;
use crate::models::{CapabilityLevel, ModelCapabilities};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const GENERAL_MODEL: &str = "google/gemma-4-26b-a4b-it:Q4_K_M";
const MED_MODEL: &str = "google/medgemma-2-26b-a4b-it:UD-Q4_K_XL";
const LEGAL_MODEL: &str = "equall/saul-instruct-v1:Q4_K_M";
const DECISION_MODEL: &str = "skippy/system-one:Q8_0";

async fn read_http_json_request(stream: &mut tokio::net::TcpStream) -> Option<(String, Value)> {
    let mut received = Vec::new();
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(end) = received.windows(4).position(|w| w == b"\r\n\r\n") {
            break end + 4;
        }
        match stream.read(&mut chunk).await {
            Ok(read) if read > 0 => received.extend_from_slice(&chunk[..read]),
            _ => return None,
        }
    };
    let head = String::from_utf8_lossy(&received[..head_end]).to_string();
    let first_line = head.lines().next().unwrap_or_default().to_string();
    let body_len = head
        .to_ascii_lowercase()
        .lines()
        .find_map(|line| line.strip_prefix("content-length:"))
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    while received.len() < head_end + body_len {
        match stream.read(&mut chunk).await {
            Ok(read) if read > 0 => received.extend_from_slice(&chunk[..read]),
            _ => return None,
        }
    }
    let body = serde_json::from_slice::<Value>(&received[head_end..head_end + body_len]).ok()?;
    Some((first_line, body))
}

async fn write_http_json_response(stream: &mut tokio::net::TcpStream, status: u16, body: &Value) {
    let bytes = serde_json::to_vec(body).expect("serialize response");
    let status_text = if status == 200 { "OK" } else { "Error" };
    let head = format!(
        "HTTP/1.1 {status} {status_text}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream.write_all(&bytes).await;
    let _ = stream.shutdown().await;
}

async fn spawn_chat_backend(
    model_id: &'static str,
    reply_text: &'static str,
    prompt_tokens: u32,
    completion_tokens: u32,
) -> (u16, Arc<AtomicUsize>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind chat backend");
    let port = listener.local_addr().expect("addr").port();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let Some((_, req)) = read_http_json_request(&mut stream).await else {
                continue;
            };
            assert_eq!(req.get("model").and_then(Value::as_str), Some(model_id));
            hits_clone.fetch_add(1, Ordering::SeqCst);
            let resp = json!({
                "id": format!("chatcmpl-{model_id}"),
                "object": "chat.completion",
                "created": 1_700_000_000,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": reply_text,
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
            });
            write_http_json_response(&mut stream, 200, &resp).await;
        }
    });
    (port, hits)
}

type DecisionHandler = Arc<dyn Fn(&Value) -> Value + Send + Sync>;

async fn spawn_decision_backend(
    handler: DecisionHandler,
) -> (u16, Arc<AtomicUsize>, Arc<Mutex<Vec<Value>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind decision backend");
    let port = listener.local_addr().expect("addr").port();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = Arc::clone(&hits);
    let payloads = Arc::new(Mutex::new(Vec::new()));
    let payloads_clone = Arc::clone(&payloads);
    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let Some((first_line, req)) = read_http_json_request(&mut stream).await else {
                continue;
            };
            assert!(
                first_line.starts_with("POST /v1/decisions "),
                "unexpected request line: {first_line}"
            );
            hits_clone.fetch_add(1, Ordering::SeqCst);
            payloads_clone.lock().unwrap().push(req.clone());
            let resp = handler(&req);
            write_http_json_response(&mut stream, 200, &resp).await;
        }
    });
    (port, hits, payloads)
}

fn chat_descriptor(
    model: &str,
    specialties: Vec<mesh::ModelSpecialty>,
    receipts: bool,
) -> mesh::ServedModelDescriptor {
    mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: model.to_owned(),
            ..Default::default()
        },
        capabilities_known: true,
        capabilities: ModelCapabilities {
            tool_use: CapabilityLevel::Supported,
            ..Default::default()
        },
        metadata: Some(mesh::ServedModelMetadata {
            workload_class: Some(mesh::ModelWorkloadClass::CausalGeneration),
            parameter_count_b: Some(26.0),
            specialties,
            ..Default::default()
        }),
        receipts,
        ..Default::default()
    }
}

fn decision_descriptor(model: &str) -> mesh::ServedModelDescriptor {
    mesh::ServedModelDescriptor {
        identity: mesh::ServedModelIdentity {
            model_name: model.to_owned(),
            ..Default::default()
        },
        capabilities_known: true,
        capabilities: ModelCapabilities {
            system_one: CapabilityLevel::Supported,
            ..Default::default()
        },
        metadata: Some(mesh::ServedModelMetadata {
            workload_class: Some(mesh::ModelWorkloadClass::Decision),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn choice_value_for_substring(question: &Value, needle: &str) -> Option<String> {
    question
        .get("choices")?
        .as_array()?
        .iter()
        .find(|choice| {
            choice
                .get("description")
                .and_then(Value::as_str)
                .is_some_and(|desc| {
                    desc.to_ascii_lowercase()
                        .contains(&needle.to_ascii_lowercase())
                })
        })
        .and_then(|choice| choice.get("value"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn build_choice_response(question_name: &str, chosen: &str, probs: &[(&str, f64)]) -> Value {
    json!({
        "model": DECISION_MODEL,
        "answers": [{
            "type": "choice",
            "name": question_name,
            "choice": chosen,
            "probabilities": probs.iter().map(|(val, p)| json!({"value": val, "probability": p})).collect::<Vec<_>>(),
            "confidence": probs.iter().find(|(val, _)| *val == chosen).map(|(_, p)| *p).unwrap_or(0.8),
        }]
    })
}

async fn send_ingress_http(
    node: &mesh::Node,
    targets: &election::ModelTargets,
    path: &str,
    extra_headers: &str,
    body: &Value,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ingress");
    let addr = listener.local_addr().expect("ingress addr");
    let (node_clone, targets_clone) = (node.clone(), targets.clone());
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept client");
        handle_api_proxy_connection(
            node_clone,
            stream.into(),
            targets_clone,
            affinity::AffinityRouter::new(),
            crate::runtime::IngressType::LocalOpenAi,
            None,
        )
        .await;
    });

    let body_bytes = serde_json::to_vec(body).expect("serialize body");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    let mut client = tokio::net::TcpStream::connect(addr)
        .await
        .expect("connect ingress");
    client.write_all(req.as_bytes()).await.expect("write head");
    client.write_all(&body_bytes).await.expect("write body");
    let mut response = Vec::new();
    tokio::time::timeout(
        std::time::Duration::from_secs(15),
        client.read_to_end(&mut response),
    )
    .await
    .expect("response within timeout")
    .expect("read response");
    let _ = server.await;
    String::from_utf8_lossy(&response).to_string()
}

fn parse_http_json_body(raw_response: &str) -> Value {
    let (_, body) = raw_response
        .split_once("\r\n\r\n")
        .expect("HTTP header terminator");
    serde_json::from_str(body).unwrap_or_else(|err| panic!("invalid JSON body ({err}): {body}"))
}

struct SpecialistTestRig {
    node: mesh::Node,
    targets: election::ModelTargets,
    gen_hits: Arc<AtomicUsize>,
    med_hits: Arc<AtomicUsize>,
    legal_hits: Arc<AtomicUsize>,
    decision_hits: Arc<AtomicUsize>,
    _decision_payloads: Arc<Mutex<Vec<Value>>>,
}

impl SpecialistTestRig {
    async fn start(
        gen_reply: &'static str,
        med_reply: &'static str,
        legal_reply: &'static str,
        decision_handler: DecisionHandler,
    ) -> Self {
        let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
            .await
            .expect("test node");
        let (gen_port, gen_hits) = spawn_chat_backend(GENERAL_MODEL, gen_reply, 20, 10).await;
        let (med_port, med_hits) = spawn_chat_backend(MED_MODEL, med_reply, 22, 12).await;
        let (legal_port, legal_hits) = spawn_chat_backend(LEGAL_MODEL, legal_reply, 18, 14).await;
        let (dec_port, decision_hits, decision_payloads) =
            spawn_decision_backend(decision_handler).await;

        node.set_hosted_models(vec![
            GENERAL_MODEL.to_owned(),
            MED_MODEL.to_owned(),
            LEGAL_MODEL.to_owned(),
            DECISION_MODEL.to_owned(),
        ])
        .await;
        node.set_served_model_descriptors(vec![
            chat_descriptor(GENERAL_MODEL, Vec::new(), true),
            chat_descriptor(
                MED_MODEL,
                vec![mesh::ModelSpecialty {
                    domain: "medical".to_owned(),
                    scope: Some("clinical medicine and clinical calculations".to_owned()),
                    description: Some("Biomedical and clinical case reasoning".to_owned()),
                }],
                true,
            ),
            chat_descriptor(
                LEGAL_MODEL,
                vec![mesh::ModelSpecialty {
                    domain: "legal".to_owned(),
                    scope: Some("Australian, US, UK, and EU case law".to_owned()),
                    description: Some(
                        "Trained on Open Australian Legal Corpus and MultiLegalPile".to_owned(),
                    ),
                }],
                true,
            ),
            decision_descriptor(DECISION_MODEL),
        ])
        .await;

        let mut targets = election::ModelTargets::default();
        targets.targets.insert(
            GENERAL_MODEL.to_owned(),
            vec![election::InferenceTarget::Local(gen_port)],
        );
        targets.targets.insert(
            MED_MODEL.to_owned(),
            vec![election::InferenceTarget::Local(med_port)],
        );
        targets.targets.insert(
            LEGAL_MODEL.to_owned(),
            vec![election::InferenceTarget::Local(legal_port)],
        );
        targets.targets.insert(
            DECISION_MODEL.to_owned(),
            vec![election::InferenceTarget::Local(dec_port)],
        );

        Self {
            node,
            targets,
            gen_hits,
            med_hits,
            legal_hits,
            decision_hits,
            _decision_payloads: decision_payloads,
        }
    }
}

/// Regression suite covering Web Searcher's four empirical routing cases in `auto` mode:
/// 1. Clinical note calculation -> MedGemma
/// 2. MV Tampa holding -> Saul-Instruct
/// 3. ACL statutory application -> keep generalist
/// 4. "debug a medical billing API" -> keep generalist
#[tokio::test]
async fn auto_mode_routes_clinical_and_tampa_to_specialists_and_keeps_acl_and_api_on_generalist() {
    let handler: DecisionHandler = Arc::new(|req: &Value| {
        let input = req.get("input").and_then(Value::as_str).unwrap_or_default();
        let q = &req["questions"][0];
        let med_val = choice_value_for_substring(q, "medgemma").expect("medgemma choice");
        let saul_val = choice_value_for_substring(q, "saul").expect("saul choice");

        if input.contains("0.9% NaCl") || input.contains("infusion rate") {
            build_choice_response(
                "route",
                &med_val,
                &[("general", 0.08), (&med_val, 0.89), (&saul_val, 0.03)],
            )
        } else if input.contains("Ruddock v Vadarlis") || input.contains("MV Tampa") {
            build_choice_response(
                "route",
                &saul_val,
                &[("general", 0.12), (&med_val, 0.02), (&saul_val, 0.86)],
            )
        } else {
            build_choice_response(
                "route",
                "general",
                &[("general", 0.91), (&med_val, 0.05), (&saul_val, 0.04)],
            )
        }
    });

    let rig = SpecialistTestRig::start(
        "general-answer",
        "0.1875 mL/kg/hr",
        "Full Federal Court held executive power under s 61 authorised preventing entry (2:1, Black CJ dissenting).",
        handler,
    )
    .await;

    // Case 1: Clinical note calculation -> MedGemma
    let r1 = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "A 64 kg patient receives 12 mL/hr of 0.9% NaCl. Calculate the weight-based infusion rate in mL/kg/hr."}]
        }),
    )
    .await;
    let j1 = parse_http_json_body(&r1);
    assert_eq!(j1["model"], MED_MODEL);
    assert_eq!(j1["choices"][0]["message"]["content"], "0.1875 mL/kg/hr");
    assert_eq!(rig.med_hits.load(Ordering::SeqCst), 1);
    assert_eq!(rig.gen_hits.load(Ordering::SeqCst), 0);

    // Case 2: MV Tampa holding -> Saul
    let r2 = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "State the holding and split in Ruddock v Vadarlis (2001) 110 FCR 491 (MV Tampa)."}]
        }),
    )
    .await;
    let j2 = parse_http_json_body(&r2);
    assert_eq!(j2["model"], LEGAL_MODEL);
    assert!(
        j2["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("Black CJ")
    );
    assert_eq!(rig.legal_hits.load(Ordering::SeqCst), 1);

    // Case 3: ACL statutory application -> keep generalist
    let r3 = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Apply ss 259-262 of the Australian Consumer Law to a laptop screen failing 14 months after purchase."}]
        }),
    )
    .await;
    let j3 = parse_http_json_body(&r3);
    assert_eq!(j3["model"], GENERAL_MODEL);
    assert_eq!(rig.gen_hits.load(Ordering::SeqCst), 1);

    // Case 4: "debug a medical billing API" -> keep generalist
    let r4 = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Help me debug a medical billing API returning HTTP 422 on ICD-10 payload validation in Rust."}]
        }),
    )
    .await;
    let j4 = parse_http_json_body(&r4);
    assert_eq!(j4["model"], GENERAL_MODEL);
    assert_eq!(rig.gen_hits.load(Ordering::SeqCst), 2);
    assert_eq!(rig.med_hits.load(Ordering::SeqCst), 1);
    assert_eq!(rig.legal_hits.load(Ordering::SeqCst), 1);
}

/// `model: "mesh"` runs BOTH generalist and specialist in parallel and picks
/// the specialist answer when both `(A,B)` and reversed `(B,A)` `/v1/decisions`
/// judge calls agree on the specialist's answer.
#[tokio::test]
async fn mesh_directive_runs_dual_models_and_selects_specialist_on_consistent_reversed_verdict() {
    let handler: DecisionHandler = Arc::new(|req: &Value| {
        let q = &req["questions"][0];
        let q_name = q.get("name").and_then(Value::as_str).unwrap_or_default();
        let input = req.get("input").and_then(Value::as_str).unwrap_or_default();
        if q_name == "route" {
            let med_val = choice_value_for_substring(q, "medgemma").expect("medgemma");
            return build_choice_response(
                "route",
                &med_val,
                &[("general", 0.25), (&med_val, 0.72)],
            );
        }
        assert_eq!(q_name, "winner");
        // Select whichever slot ("A" or "B") contains the exact 0.1875 clinical answer.
        let (_, after_a) = input.split_once("--- Response A ---").expect("Response A");
        let (resp_a, resp_b) = after_a
            .split_once("--- Response B ---")
            .expect("Response B");
        if resp_a.contains("0.1875 mL/kg/hr") {
            build_choice_response("winner", "A", &[("A", 0.91), ("B", 0.09)])
        } else {
            assert!(resp_b.contains("0.1875 mL/kg/hr"));
            build_choice_response("winner", "B", &[("A", 0.08), ("B", 0.92)])
        }
    });

    let rig = SpecialistTestRig::start(
        "The rate is approximately 0.1555 mL/kg/hr.",
        "12 mL/hr / 64 kg = 0.1875 mL/kg/hr.",
        "unused-legal",
        handler,
    )
    .await;

    let raw = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "mesh",
            "messages": [{"role": "user", "content": "Calculate mL/kg/hr for 12 mL/hr in a 64 kg adult."}]
        }),
    )
    .await;

    assert!(
        raw.to_ascii_lowercase().contains(&format!(
            "x-mesh-selected-model: {}",
            MED_MODEL.to_ascii_lowercase()
        )),
        "missing selected model header: {raw}"
    );
    let body = parse_http_json_body(&raw);
    assert_eq!(body["model"], MED_MODEL);
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "12 mL/hr / 64 kg = 0.1875 mL/kg/hr."
    );
    // Combined usage: general (20+10=30) + med (22+12=34) = 64 total tokens.
    assert_eq!(body["usage"]["total_tokens"], 64);
    assert_eq!(rig.gen_hits.load(Ordering::SeqCst), 1);
    assert_eq!(rig.med_hits.load(Ordering::SeqCst), 1);
    assert_eq!(rig.legal_hits.load(Ordering::SeqCst), 0);
    // 1 route decision + 2 order-reversed judge decisions = 3 decision calls.
    assert_eq!(rig.decision_hits.load(Ordering::SeqCst), 3);
}

/// Position-bias regression test: when the judge always picks `"A"` regardless
/// of answer order (`A` on pass 1 and `A` on pass 2 — an inconsistent verdict),
/// `model: "mesh"` MUST keep the generalist's answer rather than trusting a
/// position-biased specialist win.
#[tokio::test]
async fn mesh_directive_keeps_generalist_on_position_biased_inconsistent_verdict() {
    let handler: DecisionHandler = Arc::new(|req: &Value| {
        let q = &req["questions"][0];
        let q_name = q.get("name").and_then(Value::as_str).unwrap_or_default();
        if q_name == "route" {
            let saul_val = choice_value_for_substring(q, "saul").expect("saul");
            return build_choice_response(
                "route",
                &saul_val,
                &[("general", 0.30), (&saul_val, 0.65)],
            );
        }
        // Position-biased judge: always picks slot "A" in both orders!
        build_choice_response("winner", "A", &[("A", 0.60), ("B", 0.40)])
    });

    let rig = SpecialistTestRig::start(
        "Generalist statutory ACL analysis",
        "unused-med",
        "Specialist legal answer",
        handler,
    )
    .await;

    let raw = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "mesh",
            "messages": [{"role": "user", "content": "Assess remedies under Australian law for a defective consumer good."}]
        }),
    )
    .await;

    let body = parse_http_json_body(&raw);
    assert_eq!(
        body["model"], GENERAL_MODEL,
        "inconsistent A+A verdict must keep generalist"
    );
    assert_eq!(
        body["choices"][0]["message"]["content"],
        "Generalist statutory ACL analysis"
    );
    assert_eq!(rig.gen_hits.load(Ordering::SeqCst), 1);
    assert_eq!(rig.legal_hits.load(Ordering::SeqCst), 1);
    assert_eq!(rig.decision_hits.load(Ordering::SeqCst), 3);
}

/// Streaming SSE adaptation in `model: "mesh"` dual-answer mode delivers valid
/// OpenAI `chat.completion.chunk` frames terminated by `[DONE]`.
#[tokio::test]
async fn mesh_directive_streams_winning_dual_answer_as_sse() {
    let handler: DecisionHandler = Arc::new(|req: &Value| {
        let q = &req["questions"][0];
        let q_name = q.get("name").and_then(Value::as_str).unwrap_or_default();
        let input = req.get("input").and_then(Value::as_str).unwrap_or_default();
        if q_name == "route" {
            let saul_val = choice_value_for_substring(q, "saul").expect("saul");
            return build_choice_response(
                "route",
                &saul_val,
                &[(&saul_val, 0.85), ("general", 0.15)],
            );
        }
        let (_, after_a) = input.split_once("--- Response A ---").unwrap();
        let (resp_a, _) = after_a.split_once("--- Response B ---").unwrap();
        let pick = if resp_a.contains("Ruddock v Vadarlis") {
            "A"
        } else {
            "B"
        };
        build_choice_response("winner", pick, &[("A", 0.5), ("B", 0.5)])
    });

    let rig = SpecialistTestRig::start(
        "Generic uncertain summary",
        "unused",
        "Ruddock v Vadarlis [2001] FCA 1329 held s 61 executive power supported exclusion.",
        handler,
    )
    .await;

    let raw = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "mesh",
            "stream": true,
            "messages": [{"role": "user", "content": "What did the Full Federal Court hold in the MV Tampa case?"}]
        }),
    )
    .await;

    assert!(raw.starts_with("HTTP/1.1 200 OK"), "{raw}");
    assert!(raw.contains("Content-Type: text/event-stream"), "{raw}");
    assert!(raw.contains("Ruddock v Vadarlis [2001] FCA 1329"), "{raw}");
    assert!(raw.contains("data: [DONE]"), "{raw}");
}

/// Privacy & trust constraint test:
/// 1. When `x-mesh-trust: receipts` is set and the local decision model is NOT
///    permitted or only a remote unreceipted decision peer exists, `/v1/decisions`
///    is NEVER contacted (0 hits), preventing prompt leakage to an unreceipted
///    decision endpoint.
/// 2. When `x-mesh-exclude` excludes the node hosting the decision model,
///    `/v1/decisions` is skipped cleanly.
#[tokio::test]
async fn decision_routing_enforces_receipts_trust_and_exclude_headers() {
    let handler: DecisionHandler = Arc::new(|req: &Value| {
        let q = &req["questions"][0];
        let med_val = choice_value_for_substring(q, "medgemma").expect("medgemma");
        build_choice_response("route", &med_val, &[(&med_val, 0.95), ("general", 0.05)])
    });

    let rig = SpecialistTestRig::start("general-safe", "med-answer", "legal-answer", handler).await;
    rig.node.set_issues_receipts(GENERAL_MODEL, true);
    rig.node.set_issues_receipts(MED_MODEL, true);
    rig.node.set_issues_receipts(LEGAL_MODEL, true);
    // Decision model does NOT issue receipts!
    rig.node.set_issues_receipts(DECISION_MODEL, false);

    let raw = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "x-mesh-trust: receipts\r\n",
        &json!({
            "model": "mesh",
            "messages": [{"role": "user", "content": "Calculate mL/kg/hr for 12 mL/hr in a 64 kg patient."}]
        }),
    )
    .await;

    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    let body = parse_http_json_body(&raw);
    assert_eq!(body["model"], GENERAL_MODEL);
    assert_eq!(
        rig.decision_hits.load(Ordering::SeqCst),
        0,
        "unreceipted decision model must never receive prompt under x-mesh-trust: receipts"
    );

    // Also verify `x-mesh-exclude` naming a remote decision peer blocks contacting it.
    let remote_dec_peer_id = test_endpoint_id(0x77);
    let mut peer = super::tests::test_remote_peer(0x77, DECISION_MODEL);
    peer.served_model_descriptors = vec![decision_descriptor(DECISION_MODEL)];
    rig.node.insert_test_peer(peer).await;

    // Remove local decision target so only the remote decision peer exists, then exclude it.
    let mut remote_dec_targets = rig.targets.clone();
    remote_dec_targets.targets.remove(DECISION_MODEL);
    let exclude_header = format!(
        "x-mesh-exclude: {}\r\n",
        hex::encode(remote_dec_peer_id.as_bytes())
    );
    let raw_excluded = send_ingress_http(
        &rig.node,
        &remote_dec_targets,
        "/v1/chat/completions",
        &exclude_header,
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Calculate mL/kg/hr for 12 mL/hr in a 64 kg patient."}]
        }),
    )
    .await;
    assert!(raw_excluded.starts_with("HTTP/1.1 200"), "{raw_excluded}");
    let body_excluded = parse_http_json_body(&raw_excluded);
    assert_eq!(body_excluded["model"], GENERAL_MODEL);
    assert_eq!(rig.decision_hits.load(Ordering::SeqCst), 0);
}
