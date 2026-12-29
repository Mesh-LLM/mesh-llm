//! End-to-end ingress tests for domain-specialist routing (`/v1/decisions`
//! pre-routing in `mesh` and `auto`), generalist conversation affinity,
//! operator `specialties = []` overrides, placement-scoped specialist
//! dispatch, and decision-peer cooldown/trust enforcement.

use super::*;
use crate::models::{CapabilityLevel, ModelCapabilities};
use serde_json::{Value, json};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const GENERAL_MODEL: &str = "google/gemma-4-26b-a4b-it:Q4_K_M";
const GENERAL_MODEL_B: &str = "qwen/qwen3-30b-a3b:Q4_K_M";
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

async fn send_ingress_http_with_affinity(
    node: &mesh::Node,
    targets: &election::ModelTargets,
    affinity: &affinity::AffinityRouter,
    path: &str,
    extra_headers: &str,
    body: &Value,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ingress");
    let addr = listener.local_addr().expect("ingress addr");
    let (node_clone, targets_clone, affinity_clone) =
        (node.clone(), targets.clone(), affinity.clone());
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept client");
        handle_api_proxy_connection(
            node_clone,
            stream.into(),
            targets_clone,
            affinity_clone,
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

async fn send_ingress_http(
    node: &mesh::Node,
    targets: &election::ModelTargets,
    path: &str,
    extra_headers: &str,
    body: &Value,
) -> String {
    send_ingress_http_with_affinity(
        node,
        targets,
        &affinity::AffinityRouter::new(),
        path,
        extra_headers,
        body,
    )
    .await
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

/// Regression suite covering four empirical routing cases across both `"mesh"`
/// and `"auto"` single-model routing:
/// 1. Clinical note calculation -> MedGemma (single generation)
/// 2. MV Tampa holding -> Saul-Instruct (single generation)
/// 3. ACL statutory application -> keep generalist
/// 4. "debug a medical billing API" -> keep generalist
#[tokio::test]
async fn mesh_and_auto_route_clinical_and_tampa_to_single_specialist_and_keep_acl_and_api_on_generalist()
 {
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

    // Case 1 (`model: "mesh"`): Clinical note calculation -> MedGemma (1 generation, 1 decision)
    let r1 = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "mesh",
            "messages": [{"role": "user", "content": "A 64 kg patient receives 12 mL/hr of 0.9% NaCl. Calculate the weight-based infusion rate in mL/kg/hr."}]
        }),
    )
    .await;
    let j1 = parse_http_json_body(&r1);
    assert_eq!(j1["model"], MED_MODEL);
    assert_eq!(j1["choices"][0]["message"]["content"], "0.1875 mL/kg/hr");
    assert_eq!(rig.med_hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        rig.gen_hits.load(Ordering::SeqCst),
        0,
        "built-in `mesh` must execute only the chosen model without dual generation"
    );
    assert_eq!(rig.decision_hits.load(Ordering::SeqCst), 1);

    // Case 2 (`model: "auto"`): MV Tampa holding -> Saul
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

    // Case 3 (`model: "mesh"`): ACL statutory application -> keep generalist
    let r3 = send_ingress_http(
        &rig.node,
        &rig.targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "mesh",
            "messages": [{"role": "user", "content": "Apply ss 259-262 of the Australian Consumer Law to a laptop screen failing 14 months after purchase."}]
        }),
    )
    .await;
    let j3 = parse_http_json_body(&r3);
    assert_eq!(j3["model"], GENERAL_MODEL);
    assert_eq!(rig.gen_hits.load(Ordering::SeqCst), 1);

    // Case 4 (`model: "auto"`): "debug a medical billing API" -> keep generalist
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
    rig.node.endpoint.close().await;
}

/// Conversation affinity regression test (`Virgile-pct`):
/// With two equal generalists and a specialist in the pool, multi-turn
/// conversations stay pinned to the first chosen generalist across generalist
/// turns (both with and without a decision model), while a specialist turn
/// detours to the specialist and the following turn returns to the same
/// generalist.
#[tokio::test]
async fn multi_turn_conversation_preserves_pinned_generalist_when_specialist_is_in_pool() {
    let handler: DecisionHandler = Arc::new(|req: &Value| {
        let input = req.get("input").and_then(Value::as_str).unwrap_or_default();
        let q = &req["questions"][0];
        let med_val = choice_value_for_substring(q, "medgemma").expect("medgemma choice");
        if input.contains("0.9% NaCl") {
            build_choice_response("route", &med_val, &[(&med_val, 0.92), ("general", 0.08)])
        } else {
            build_choice_response("route", "general", &[("general", 0.94), (&med_val, 0.06)])
        }
    });

    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("node");
    let (gen_a_port, gen_a_hits) = spawn_chat_backend(GENERAL_MODEL, "reply-a", 20, 10).await;
    let (gen_b_port, gen_b_hits) = spawn_chat_backend(GENERAL_MODEL_B, "reply-b", 20, 10).await;
    let (med_port, med_hits) = spawn_chat_backend(MED_MODEL, "reply-med", 20, 10).await;
    let (dec_port, _dec_hits, _) = spawn_decision_backend(handler).await;

    node.set_hosted_models(vec![
        GENERAL_MODEL.to_owned(),
        GENERAL_MODEL_B.to_owned(),
        MED_MODEL.to_owned(),
        DECISION_MODEL.to_owned(),
    ])
    .await;
    node.set_served_model_descriptors(vec![
        chat_descriptor(GENERAL_MODEL, Vec::new(), true),
        chat_descriptor(GENERAL_MODEL_B, Vec::new(), true),
        chat_descriptor(
            MED_MODEL,
            vec![mesh::ModelSpecialty {
                domain: "medical".to_owned(),
                scope: Some("clinical".to_owned()),
                description: None,
            }],
            true,
        ),
        decision_descriptor(DECISION_MODEL),
    ])
    .await;

    let mut targets_with_dec = election::ModelTargets::default();
    targets_with_dec.targets.insert(
        GENERAL_MODEL.to_owned(),
        vec![election::InferenceTarget::Local(gen_a_port)],
    );
    targets_with_dec.targets.insert(
        GENERAL_MODEL_B.to_owned(),
        vec![election::InferenceTarget::Local(gen_b_port)],
    );
    targets_with_dec.targets.insert(
        MED_MODEL.to_owned(),
        vec![election::InferenceTarget::Local(med_port)],
    );
    targets_with_dec.targets.insert(
        DECISION_MODEL.to_owned(),
        vec![election::InferenceTarget::Local(dec_port)],
    );

    // 1. Without a decision model on the mesh: 12 turns of one conversation
    //    must stay on the same generalist instead of jumping between the two.
    let mut targets_no_dec = targets_with_dec.clone();
    targets_no_dec.targets.remove(DECISION_MODEL);
    let affinity_no_dec = affinity::AffinityRouter::with_config(true, true);
    let mut messages = vec![
        json!({"role": "system", "content": "You are a helpful coding assistant."}),
        json!({"role": "user", "content": "Explain ownership in Rust."}),
    ];
    let mut first_chosen: Option<String> = None;
    for turn in 0..12 {
        let raw = send_ingress_http_with_affinity(
            &node,
            &targets_no_dec,
            &affinity_no_dec,
            "/v1/chat/completions",
            "",
            &json!({
                "model": "auto",
                "messages": messages,
            }),
        )
        .await;
        let body = parse_http_json_body(&raw);
        let chosen = body["model"].as_str().expect("model").to_owned();
        if let Some(expected) = &first_chosen {
            assert_eq!(
                &chosen, expected,
                "turn {turn} jumped generalists without decision model"
            );
        } else {
            assert!(chosen == GENERAL_MODEL || chosen == GENERAL_MODEL_B);
            first_chosen = Some(chosen.clone());
        }
        messages.push(json!({"role": "assistant", "content": format!("answer {turn}")}));
        messages.push(json!({"role": "user", "content": format!("follow-up {turn}")}));
    }

    // 2. With a decision model: turn 1 picks a generalist, turn 2 detours to
    //    MedGemma, and turns 3..8 all return to the exact same generalist.
    gen_a_hits.store(0, Ordering::SeqCst);
    gen_b_hits.store(0, Ordering::SeqCst);
    med_hits.store(0, Ordering::SeqCst);
    let affinity_with_dec = affinity::AffinityRouter::with_config(true, true);
    let mut conv = vec![
        json!({"role": "system", "content": "Workspace assistant session 42."}),
        json!({"role": "user", "content": "Write a small helper function in Rust."}),
    ];
    let t1 = parse_http_json_body(
        &send_ingress_http_with_affinity(
            &node,
            &targets_with_dec,
            &affinity_with_dec,
            "/v1/chat/completions",
            "",
            &json!({"model": "mesh", "messages": conv}),
        )
        .await,
    );
    let pinned_gen = t1["model"].as_str().expect("t1 model").to_owned();
    assert!(pinned_gen == GENERAL_MODEL || pinned_gen == GENERAL_MODEL_B);

    conv.push(json!({"role": "assistant", "content": "fn helper() {}"}));
    conv.push(json!({"role": "user", "content": "A 64 kg patient receives 12 mL/hr of 0.9% NaCl. Calculate mL/kg/hr."}));
    let t2 = parse_http_json_body(
        &send_ingress_http_with_affinity(
            &node,
            &targets_with_dec,
            &affinity_with_dec,
            "/v1/chat/completions",
            "",
            &json!({"model": "mesh", "messages": conv}),
        )
        .await,
    );
    assert_eq!(t2["model"], MED_MODEL);

    conv.push(json!({"role": "assistant", "content": "0.1875 mL/kg/hr"}));
    for follow in 0..6 {
        conv.push(json!({"role": "user", "content": format!("Refactor step {follow} in Rust.")}));
        let tn = parse_http_json_body(
            &send_ingress_http_with_affinity(
                &node,
                &targets_with_dec,
                &affinity_with_dec,
                "/v1/chat/completions",
                "",
                &json!({"model": "mesh", "messages": conv}),
            )
            .await,
        );
        assert_eq!(
            tn["model"].as_str(),
            Some(pinned_gen.as_str()),
            "post-specialist turn {follow} must return to pinned generalist"
        );
        conv.push(json!({"role": "assistant", "content": "done"}));
    }
    assert_eq!(med_hits.load(Ordering::SeqCst), 1);
    node.endpoint.close().await;
}

/// Operator override & header fallback regression test:
/// 1. A remote peer advertising `MedGemma` with `specialties = []` (explicit
///    generalist override) is treated as a generalist, NOT re-tagged from its
///    curated model name.
/// 2. When `x-mesh-exclude` excludes the only generalist host, automatic
///    routing falls back to a servable specialist rather than selecting an
///    unservable generalist that 409s.
#[tokio::test]
async fn remote_empty_specialties_stay_generalist_and_excluded_generalist_falls_back_to_specialist()
{
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("node");
    // Remote peer hosts MedGemma with explicit `specialties = []` (generalist override).
    let mut remote_med = super::tests::test_remote_peer(0x41, MED_MODEL);
    remote_med.served_model_descriptors = vec![chat_descriptor(MED_MODEL, Vec::new(), true)];
    node.insert_test_peer(remote_med).await;

    let descriptors = node.all_served_model_descriptors().await;
    let names = vec![MED_MODEL.to_owned()];
    let candidates =
        workload_routing::routing_candidates(&node, &names, "/v1/chat/completions", &descriptors)
            .await;
    assert_eq!(candidates.len(), 1);
    assert!(
        !candidates[0].is_specialist(),
        "remote peer advertising specialties = [] must remain a generalist: {:?}",
        candidates[0].specialties
    );

    // Now host generalist on a remote peer that the client excludes, and host a
    // specialist locally: `auto` must fall back to the servable local specialist.
    let node2 = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("node2");
    let mut remote_gen = super::tests::test_remote_peer(0x42, GENERAL_MODEL);
    let remote_gen_id = remote_gen.id;
    remote_gen.served_model_descriptors = vec![chat_descriptor(GENERAL_MODEL, Vec::new(), true)];
    node2.insert_test_peer(remote_gen).await;

    let (med_port, med_hits) = spawn_chat_backend(MED_MODEL, "med-fallback", 12, 6).await;
    node2.set_hosted_models(vec![MED_MODEL.to_owned()]).await;
    node2
        .set_served_model_descriptors(vec![chat_descriptor(
            MED_MODEL,
            vec![mesh::ModelSpecialty {
                domain: "medical".to_owned(),
                scope: None,
                description: None,
            }],
            true,
        )])
        .await;
    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        MED_MODEL.to_owned(),
        vec![election::InferenceTarget::Local(med_port)],
    );

    let exclude_header = format!(
        "x-mesh-exclude: {}\r\n",
        hex::encode(remote_gen_id.as_bytes())
    );
    let raw = send_ingress_http(
        &node2,
        &targets,
        "/v1/chat/completions",
        &exclude_header,
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Hello there"}]
        }),
    )
    .await;
    assert!(raw.starts_with("HTTP/1.1 200"), "{raw}");
    let body = parse_http_json_body(&raw);
    assert_eq!(body["model"], MED_MODEL);
    assert_eq!(med_hits.load(Ordering::SeqCst), 1);

    node.endpoint.close().await;
    node2.endpoint.close().await;
}

/// Placement-scoped specialist dispatch test:
/// When two placements share `SHARED_MODEL` — local generalist (`specialties = []`)
/// and remote specialist (`domain = "medical"`) — selecting `SHARED_MODEL` via
/// its medical specialty scopes `automatic_execution_candidates` to the remote
/// specialist placement rather than letting the local generalist replica
/// execute the specialist-routed turn.
#[tokio::test]
async fn selected_specialty_scopes_execution_candidates_to_matching_placement() {
    const SHARED_MODEL: &str = "org/shared-finetune:Q4_K_M";
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("node");
    node.set_hosted_models(vec![SHARED_MODEL.to_owned()]).await;
    node.set_served_model_descriptors(vec![chat_descriptor(SHARED_MODEL, Vec::new(), true)])
        .await;

    let mut specialist_peer = super::tests::test_remote_peer(0x55, SHARED_MODEL);
    let specialist_peer_id = specialist_peer.id;
    let med_spec = mesh::ModelSpecialty {
        domain: "medical".to_owned(),
        scope: Some("cardiology".to_owned()),
        description: None,
    };
    specialist_peer.served_model_descriptors =
        vec![chat_descriptor(SHARED_MODEL, vec![med_spec.clone()], true)];
    node.insert_test_peer(specialist_peer).await;

    let candidates = vec![
        election::InferenceTarget::Local(9100),
        election::InferenceTarget::Remote(specialist_peer_id),
    ];
    let filtered = workload_routing::specialty_capable_targets(
        &node,
        SHARED_MODEL,
        "/v1/chat/completions",
        Some(&med_spec),
        candidates,
    )
    .await;
    assert_eq!(
        filtered,
        vec![election::InferenceTarget::Remote(specialist_peer_id)],
        "only the placement advertising the chosen specialty may serve the specialist route"
    );
    node.endpoint.close().await;
}

/// Privacy & trust constraint test:
/// 1. When `x-mesh-trust: receipts` is set and the local decision model does
///    not issue receipts, `/v1/decisions` is NEVER contacted (0 hits),
///    preventing prompt leakage to an unreceipted decision endpoint.
/// 2. When only a remote decision peer exists, `x-mesh-exclude` naming
///    `peer.id` prevents contacting it, whereas omitting `x-mesh-exclude`
///    selects the remote decision peer (and cools it down on unreachable
///    failure).
#[tokio::test]
async fn decision_routing_enforces_receipts_trust_and_remote_peer_exclude_headers() {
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

    // Insert a remote decision peer and remove the local decision target.
    let mut peer = super::tests::test_remote_peer(0x77, DECISION_MODEL);
    let remote_dec_peer_id = peer.id;
    peer.served_model_descriptors = vec![decision_descriptor(DECISION_MODEL)];
    rig.node.insert_test_peer(peer).await;
    rig.node
        .set_hosted_models(vec![
            GENERAL_MODEL.to_owned(),
            MED_MODEL.to_owned(),
            LEGAL_MODEL.to_owned(),
        ])
        .await;

    let mut remote_dec_targets = rig.targets.clone();
    remote_dec_targets.targets.remove(DECISION_MODEL);

    // 1. With `x-mesh-exclude` set to `peer.id`, the remote decision peer is
    //    never selected (nor placed into failure cooldown).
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
    assert_eq!(parse_http_json_body(&raw_excluded)["model"], GENERAL_MODEL);
    assert!(
        !super::super::specialist_routing::is_decision_target_cooling_for_test(
            rig.node.id(),
            &election::InferenceTarget::Remote(remote_dec_peer_id),
        ),
        "excluded remote decision peer must not even be attempted"
    );

    // 2. Without `x-mesh-exclude`, the remote decision peer IS selected, fails
    //    fast (no reachable address), falls back to the generalist, and enters
    //    cooldown so subsequent requests skip it immediately.
    let raw_unexcluded = send_ingress_http(
        &rig.node,
        &remote_dec_targets,
        "/v1/chat/completions",
        "",
        &json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "Calculate mL/kg/hr for 12 mL/hr in a 64 kg patient."}]
        }),
    )
    .await;
    assert!(
        raw_unexcluded.starts_with("HTTP/1.1 200"),
        "{raw_unexcluded}"
    );
    assert_eq!(
        parse_http_json_body(&raw_unexcluded)["model"],
        GENERAL_MODEL
    );
    assert!(
        super::super::specialist_routing::is_decision_target_cooling_for_test(
            rig.node.id(),
            &election::InferenceTarget::Remote(remote_dec_peer_id),
        ),
        "unreachable remote decision peer must be attempted when unexcluded and placed in cooldown"
    );

    rig.node.endpoint.close().await;
}

/// A session hint (`user`, `session_id`, `prompt_cache_key`) pins one model for
/// every request that carries it. A turn that brings tools must still reach a
/// model that can use them, with or without a specialist in the pool.
#[tokio::test]
async fn pinned_model_without_tool_use_yields_when_a_turn_brings_tools() {
    let node = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("node");
    let (plain_port, _) = spawn_chat_backend(GENERAL_MODEL, "plain", 20, 10).await;
    let (tools_port, _) = spawn_chat_backend(GENERAL_MODEL_B, "tools", 20, 10).await;
    node.set_hosted_models(vec![GENERAL_MODEL.to_owned()]).await;
    let mut plain = chat_descriptor(GENERAL_MODEL, Vec::new(), true);
    plain.capabilities.tool_use = CapabilityLevel::None;
    node.set_served_model_descriptors(vec![
        plain,
        chat_descriptor(GENERAL_MODEL_B, Vec::new(), true),
    ])
    .await;

    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        GENERAL_MODEL.to_owned(),
        vec![election::InferenceTarget::Local(plain_port)],
    );
    let affinity = affinity::AffinityRouter::with_config(true, true);
    let chat = json!({
        "model": "auto",
        "user": "alice",
        "messages": [{"role": "user", "content": "Hello."}],
    });
    let first = parse_http_json_body(
        &send_ingress_http_with_affinity(
            &node,
            &targets,
            &affinity,
            "/v1/chat/completions",
            "",
            &chat,
        )
        .await,
    );
    assert_eq!(first["model"], GENERAL_MODEL);
    let session = affinity::auto_model_session_key(Some(&chat)).expect("session key");
    assert_eq!(
        affinity.lookup_auto_model(session).as_deref(),
        Some(GENERAL_MODEL)
    );

    // A model with tool use joins, then the same session sends tools.
    node.set_hosted_models(vec![GENERAL_MODEL.to_owned(), GENERAL_MODEL_B.to_owned()])
        .await;
    targets.targets.insert(
        GENERAL_MODEL_B.to_owned(),
        vec![election::InferenceTarget::Local(tools_port)],
    );
    let mut with_tools = chat.clone();
    with_tools["tools"] = json!([{
        "type": "function",
        "function": {"name": "read_file", "parameters": {"type": "object"}},
    }]);
    let second = parse_http_json_body(
        &send_ingress_http_with_affinity(
            &node,
            &targets,
            &affinity,
            "/v1/chat/completions",
            "",
            &with_tools,
        )
        .await,
    );
    assert_eq!(second["model"], GENERAL_MODEL_B);
    node.endpoint.close().await;
}

/// Regression: when a pinned host sets `specialties = []` (generalist) and an
/// excluded peer advertises the same model as a specialist, `x-mesh-exclude` /
/// `x-mesh-target` must derive generalist vs specialist roles from eligible
/// placements so the pinned generalist is not misclassified as a specialist and
/// discarded from the session cache.
#[tokio::test]
async fn mixed_replica_generalist_pin_survives_excluded_specialist_peer() {
    let client = mesh::Node::new_for_tests(mesh::NodeRole::Worker)
        .await
        .expect("client");

    let (local_port, _local_hits) = spawn_chat_backend(GENERAL_MODEL, "generalist", 10, 5).await;

    client
        .set_hosted_models(vec![GENERAL_MODEL.to_owned()])
        .await;
    client
        .set_served_model_descriptors(vec![chat_descriptor(GENERAL_MODEL, Vec::new(), false)])
        .await;
    let mut specialist_peer = super::tests::test_remote_peer(0x88, GENERAL_MODEL);
    let specialist_peer_id = specialist_peer.id;
    specialist_peer.served_model_descriptors = vec![chat_descriptor(
        GENERAL_MODEL,
        vec![mesh::ModelSpecialty {
            domain: "medical".into(),
            scope: Some("clinical".into()),
            description: None,
        }],
        false,
    )];
    client.insert_test_peer(specialist_peer).await;

    let mut targets = election::ModelTargets::default();
    targets.targets.insert(
        GENERAL_MODEL.to_owned(),
        vec![
            election::InferenceTarget::Local(local_port),
            election::InferenceTarget::Remote(specialist_peer_id),
        ],
    );

    let affinity = affinity::AffinityRouter::with_config(true, true);
    let chat = json!({
        "model": "auto",
        "user": "mixed-replica-user",
        "messages": [{"role": "user", "content": "Hello."}],
    });
    let session = affinity::auto_model_session_key(Some(&chat)).expect("session key");
    affinity.remember_auto_model(session, GENERAL_MODEL);

    let pin_headers = format!("x-mesh-target: {}\r\n", hex::encode(client.id().as_bytes()));
    let resp = parse_http_json_body(
        &send_ingress_http_with_affinity(
            &client,
            &targets,
            &affinity,
            "/v1/chat/completions",
            &pin_headers,
            &chat,
        )
        .await,
    );
    assert_eq!(resp["model"], GENERAL_MODEL);
    assert_eq!(
        affinity.lookup_auto_model(session).as_deref(),
        Some(GENERAL_MODEL),
        "generalist pin must survive when specialist peer is excluded by x-mesh-target"
    );

    let exclude_headers = format!(
        "x-mesh-exclude: {}\r\n",
        hex::encode(specialist_peer_id.as_bytes())
    );
    let resp2 = parse_http_json_body(
        &send_ingress_http_with_affinity(
            &client,
            &targets,
            &affinity,
            "/v1/chat/completions",
            &exclude_headers,
            &chat,
        )
        .await,
    );
    assert_eq!(resp2["model"], GENERAL_MODEL);
    assert_eq!(
        affinity.lookup_auto_model(session).as_deref(),
        Some(GENERAL_MODEL),
        "generalist pin must survive when specialist peer is excluded by x-mesh-exclude"
    );

    client.endpoint.close().await;
}
