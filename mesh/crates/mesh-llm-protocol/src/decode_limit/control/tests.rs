use super::*;
use crate::decode_limit::tests::{Paths, declared, listed, sender};
use crate::protocol::MAX_CONTROL_FRAME_BYTES;

#[test]
fn the_control_tables_cover_the_node_schema() {
    let schema = include_str!("../../../proto/node.proto");
    assert_eq!(listed(TUNNEL_MAP), declared(schema, "TunnelMap"));
    assert_eq!(
        listed(OWNER_CONTROL),
        declared(schema, "OwnerControlEnvelope")
    );
}

/// Skippy's schema isn't in this repository, so this asks its decoder.
#[test]
fn the_stage_tables_have_every_message_and_list_of_skippys_schema() {
    assert_eq!(
        listed(STAGE_REQUEST),
        accepted::<stage::StageControlRequest>(&[])
    );
    assert_eq!(
        listed(STAGE_RESPONSE),
        accepted::<stage::StageControlResponse>(&[])
    );
}

/// The total has to be at least what the lists hold that grow the most. Lists in
/// one message are checked together, so that none stands in for a missing one.
#[test]
fn the_total_counts_the_lists_in_other_messages() {
    fn held<T>(list: &[T]) -> usize {
        list.len().next_power_of_two() * size_of::<T>()
    }
    fn check(name: &str, message: &impl Message, table: &[Field], held: usize) {
        let counted = decoded_size(&message.encode_to_vec(), table).unwrap().total;
        assert!(counted >= held, "{name}: counted {counted}, held {held}");
    }
    let part = stage::ActivationPartDescriptor {
        dimensions: vec![0; 40_000],
        byte_strides: vec![0; 40_000],
        ..Default::default()
    };
    let lists = held(&part.dimensions) + held(&part.byte_strides);
    check("part", &part, ACTIVATION_PART, lists);
    let boundary = stage::ActivationBoundaryDescriptor {
        parts: vec![Default::default(); 1025],
        ..Default::default()
    };
    check(
        "parts",
        &boundary,
        ACTIVATION_BOUNDARY,
        held(&boundary.parts),
    );
    let admission = stage::StageAdmissionDescriptor {
        resident_tensor_ids: vec![String::new(); 1025],
        sidecars: vec![Default::default(); 1025],
        profiles: vec![Default::default(); 1025],
        ..Default::default()
    };
    let lists = held(&admission.resident_tensor_ids)
        + held(&admission.sidecars)
        + held(&admission.profiles);
    check("admission", &admission, ADMISSION, lists);
    let load = stage::LoadStage {
        topology_stages: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("topology", &load, LOAD_STAGE, held(&load.topology_stages));
    let inventory = stage::LayerInventory {
        missing_ranges: vec![Default::default(); 1025],
        ..Default::default()
    };
    check(
        "ranges",
        &inventory,
        LAYER_INVENTORY,
        held(&inventory.missing_ranges),
    );
    let map = wire::TunnelMap {
        entries: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("tunnels", &map, TUNNEL_MAP, held(&map.entries));
    let config = wire::NodeConfigSnapshot {
        models: vec![Default::default(); 1025],
        plugins: vec![Default::default(); 1025],
        ..Default::default()
    };
    let lists = held(&config.models) + held(&config.plugins);
    check("config", &config, CONFIG, lists);
    let apply = wire::OwnerControlApplyConfigRequest {
        plugin_command_approvals: vec![Default::default(); 1025],
        ..Default::default()
    };
    check(
        "approvals",
        &apply,
        APPLY_CONFIG,
        held(&apply.plugin_command_approvals),
    );
    let applied = wire::OwnerControlApplyConfigResponse {
        diagnostics: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("diagnostics", &applied, APPLIED, held(&applied.diagnostics));
    let inventory = wire::OwnerControlRefreshInventory {
        entries: vec![Default::default(); 1025],
        ..Default::default()
    };
    check("inventory", &inventory, INVENTORY, held(&inventory.entries));
}

/// Far more than any node sends: decoded the same as without the limit, which is
/// at least four times what they take.
#[test]
fn large_healthy_messages_from_known_peers_decode_unchanged() {
    fn check<T: Message + Default + PartialEq>(
        message: T,
        table: &[Field],
        decode: fn(&[u8]) -> Result<T>,
    ) {
        let bytes = message.encode_to_vec();
        assert!(bytes.len() <= MAX_CONTROL_FRAME_BYTES);
        let counted = decoded_size(&bytes, table).unwrap().total;
        assert!(counted <= MAX_MESSAGE_MEMORY / 4, "counted {counted}");
        assert!(decode(&bytes).unwrap() == message);
    }
    let names = |count: usize| -> Vec<String> {
        (0..count)
            .map(|i| format!("blk.{i}.ffn_gate_exps.weight"))
            .collect()
    };
    let map = wire::TunnelMap {
        owner_peer_id: sender().to_vec(),
        entries: vec![
            wire::TunnelEntry {
                target_peer_id: sender().to_vec(),
                relay_peer_id: Some(sender().to_vec()),
                tunnel_port: 9337,
            };
            100_000
        ],
    };
    check(map, TUNNEL_MAP, decode_tunnel_map);

    let owner = wire::OwnerControlEnvelope {
        r#gen: 1,
        request: Some(wire::OwnerControlRequest {
            apply_config: Some(wire::OwnerControlApplyConfigRequest {
                config: Some(wire::NodeConfigSnapshot {
                    models: names(5_000)
                        .into_iter()
                        .map(|model| wire::NodeModelEntry {
                            model,
                            ..Default::default()
                        })
                        .collect(),
                    plugins: vec![
                        wire::NodePluginEntry {
                            name: "plugin".into(),
                            args: names(50),
                            ..Default::default()
                        };
                        200
                    ],
                    config_toml: Some("x".repeat(4 * 1024 * 1024)),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    check(owner, OWNER_CONTROL, decode_owner_control);

    let admission = stage::StageAdmissionDescriptor {
        resident_tensor_ids: names(2_000),
        profiles: vec![
            stage::StageAdmissionProfile {
                activation_imports: names(20),
                activation_exports: names(20),
                ..Default::default()
            };
            20
        ],
        ..Default::default()
    };
    let request = stage::StageControlRequest {
        command: Some(stage::stage_control_request::Command::LoadStage(
            stage::LoadStage {
                admission: Some(admission.clone()),
                topology_stages: vec![
                    stage::StageTopologyStage {
                        stage_id: "stage-1".into(),
                        node_id: sender().to_vec(),
                        ..Default::default()
                    };
                    500
                ],
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    check(request, STAGE_REQUEST, decode_stage_request);

    let status = stage::StageStatus {
        stage_id: "stage-1".into(),
        admission_state: Some(stage::stage_status::AdmissionState::Admitted(
            stage::StageAdmissionAdmitted {
                descriptor: Some(admission),
            },
        )),
        ..Default::default()
    };
    let response = stage::StageControlResponse {
        r#gen: 1,
        response: Some(stage::stage_control_response::Response::StageStatuses(
            stage::StageStatusList {
                statuses: vec![status; 50],
            },
        )),
    };
    check(response, STAGE_RESPONSE, decode_stage_response);
}

/// The same as [`declared`] for the message at the path `above` in `T`, from what
/// is left of two values with the same tag: a list keeps both.
/// shortcut: a map looks like a message, tell them apart once Skippy has one.
fn accepted<T: Message + Default>(above: &[u32]) -> Paths {
    fn field(tag: u32, value: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        prost::encoding::bytes::encode(tag, &value.to_vec(), &mut bytes);
        bytes
    }
    let mut paths = Paths::new();
    for tag in 1..1000 {
        let sent = |value: &[u8], times: usize| {
            let values = field(tag, value).repeat(times);
            let tags = above.iter().rev();
            tags.fold(values, |inner, tag| field(*tag, &inner))
        };
        let kept = |value: &[u8]| {
            let message = T::decode(sent(value, 2).as_slice())?;
            Ok::<_, DecodeError>(message.encode_to_vec())
        };
        // A single number has another wire type.
        let Ok(empty) = kept(&[]) else { continue };
        let list = empty == sent(&[], 2);
        let kind = match kept(&[0; 8]) {
            // Zeros are fine as text or numbers, but no message has a tag 0.
            Err(_) if list => "messages",
            Err(_) => "message",
            Ok(_) if list => "texts",
            Ok(zeros) if zeros.len() > sent(&[0; 8], 1).len() => "numbers",
            Ok(_) => continue,
        };
        let path = [above, &[tag]].concat();
        if kind.starts_with("message") {
            paths.extend(accepted::<T>(&path));
        }
        paths.insert(path, kind);
    }
    paths
}
