#[test]
fn host_enumeration_controls_device_details_in_both_stage_replies() {
    use crate::inference::skippy::{StageControlResponse, StageReadyResponse, StageRuntimeState};

    let mut status = stage_status_from_load(&test_stage_load_request(), StageRuntimeState::Ready);
    status.selected_device = Some(skippy_protocol::StageDevice {
        backend_device: "CUDA1".to_string(),
        stable_id: Some("pci:0000:41:00.0".to_string()),
        index: Some(1),
        vram_bytes: Some(12 << 30),
    });
    status.error = None;
    let mut failed = status.clone();
    failed.stage_id = "stage-2".to_string();
    failed.state = StageRuntimeState::Failed;
    failed.error = Some("CUDA1 failed".to_string());
    let ready = StageControlResponse::Ready(StageReadyResponse {
        accepted: true,
        removed_running_stage: false,
        status: status.clone(),
        error: None,
    });
    let statuses = StageControlResponse::Status(vec![status.clone(), failed]);
    for enumerate_host in [false, true] {
        let round_trip = |response| {
            let frame = stage_control_response_to_proto(response, enumerate_host);
            let bytes = frame.encode_to_vec();
            if !enumerate_host {
                let wire = String::from_utf8_lossy(&bytes);
                assert!(!wire.contains("CUDA1"));
                assert!(!wire.contains("pci:0000:41:00.0"));
            }
            stage_control_response_from_proto(frame).unwrap()
        };
        let StageControlResponse::Ready(reply) = round_trip(ready.clone()) else {
            panic!("expected ready");
        };
        let StageControlResponse::Status(list) = round_trip(statuses.clone()) else {
            panic!("expected statuses");
        };
        assert!(reply.accepted);
        assert_eq!(list.len(), 2);
        let expected = status.selected_device.as_ref().filter(|_| enumerate_host);
        for snapshot in [&reply.status, &list[0], &list[1]] {
            assert_eq!(snapshot.selected_device.as_ref(), expected);
            assert_eq!(snapshot.run_id, status.run_id);
        }
        assert_eq!(list[1].state, StageRuntimeState::Failed);
        assert!(list[1].error.is_some());
    }
}

#[tokio::test]
async fn private_stage_load_keeps_native_device_errors_on_the_worker() -> Result<()> {
    use crate::inference::skippy::{StageControlRequest, StageControlResponse};

    let mut node = Node::new_for_tests(crate::mesh::NodeRole::Worker).await?;
    let load = test_stage_load_request();
    assert!(load.selected_device.is_none());
    for pinned in [false, true] {
        node.advertised_memory.worker_device_pinned = pinned;
        for enumerate in [false, true] {
            node.enumerate_host = enumerate;
            let response = node.stage_execution_failure_response(
                make_test_endpoint_id(1),
                StageControlRequest::Load(load.clone()),
                anyhow::anyhow!("device=CUDA1 (pci:0000:41:00.0)"),
            )?;
            let frame = stage_control_response_to_proto(response, enumerate);
            let bytes = frame.encode_to_vec();
            let wire = String::from_utf8_lossy(&bytes);
            assert_eq!(wire.contains("CUDA1"), enumerate);
            assert_eq!(wire.contains("pci:0000:41:00.0"), enumerate);
            let StageControlResponse::Ready(reply) = stage_control_response_from_proto(frame)?
            else {
                panic!("expected rejected stage");
            };
            assert!(!reply.accepted);
            assert_eq!(reply.error.unwrap().contains("worker log"), !enumerate);
        }
    }
    Ok(())
}

#[test]
fn private_status_hides_backend_errors_but_keeps_stop_rejections() {
    use crate::inference::skippy::{StageControlResponse, StageReadyResponse, StageRuntimeState};

    let mut status = stage_status_from_load(&test_stage_load_request(), StageRuntimeState::Failed);
    assert!(status.selected_device.is_none());
    status.error = Some("CUDA1 failed on pci:0000:41:00.0".to_string());
    let refusal = "stale shutdown generation";
    let ready = StageControlResponse::Ready(StageReadyResponse {
        accepted: false,
        removed_running_stage: false,
        status: status.clone(),
        error: Some(refusal.to_string()),
    });
    for response in [ready, StageControlResponse::Status(vec![status])] {
        let frame = stage_control_response_to_proto(response, false);
        let bytes = frame.encode_to_vec();
        let wire = String::from_utf8_lossy(&bytes);
        assert!(!wire.contains("CUDA1"));
        assert!(!wire.contains("pci:"));
        assert!(wire.contains("worker log"));
        if let StageControlResponse::Ready(reply) =
            stage_control_response_from_proto(frame).unwrap()
        {
            assert_eq!(reply.error.as_deref(), Some(refusal));
        }
    }
}
