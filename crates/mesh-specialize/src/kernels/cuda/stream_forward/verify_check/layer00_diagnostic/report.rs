use super::*;

fn persistent(left: &Capture, right: &Capture) -> Result<Value> {
    Ok(
        json!({"history": compare(&left.history, &right.history, Encoding::Bf16)?,
        "recurrent": compare(&left.recurrent, &right.recurrent, Encoding::Fp32)?}),
    )
}

pub(super) fn build_report(
    stream: &StreamForward<'_, '_, '_>,
    weights: &GdnWeights,
    base: &Capture,
    captures: [&Capture; 4],
    tokens: [u32; 2],
) -> Result<Value> {
    let [one, sequential, two, recorded] = captures;
    let shapes = &stream.shapes;
    let row_bytes = shapes.hidden * 2;
    let cursor_unchanged = captures
        .iter()
        .all(|capture| capture.past == base.past && capture.poisoned == base.poisoned);
    let neutral = persistent(two, recorded)?;
    let input_neutral = compare(&two.hidden, &recorded.hidden, Encoding::Bf16)?;
    let recording_neutral = neutral["history"]["equal_bits"] == true
        && neutral["recurrent"]["equal_bits"] == true
        && input_neutral["equal_bits"] == true;
    let prefill = stream.kernels.gdn_prefill_schedule.select(2);
    let live_ninfer = !prefill.is_chunked()
        && !prefill.is_ninfer()
        && stream
            .kernels
            .gdn_decode_schedule
            .uses_ninfer(2, shapes.gdn_head_width);
    Ok(json!({
        "scope": "isolated entry and layer00 GDN only; stop before MLP",
        "execution": "eager isolated calls even when original strict cases use graphs",
        "initial_states_equal_base": true, "cursors_unchanged": cursor_unchanged,
        "required_neutrality_checks": {"recording_persistent_state": neutral,
            "recording_input_both_rows": input_neutral, "passed": recording_neutral && cursor_unchanged},
        "observations_are_not_recovery_criteria": true,
        "base": base.report(&[])?, "A_one_step": one.report(&tokens[..1])?,
        "A2_sequential_two_steps": sequential.report(&tokens[1..])?,
        "B_two_steps": two.report(&tokens)?, "R_recorded_two_steps": recorded.report(&tokens)?,
        "shapes": {"carried_hidden_A": [1, shapes.hidden], "carried_hidden_B_R": [2, shapes.hidden],
            "history": [3, shapes.gdn_qkv()], "recurrent": [shapes.gdn_value_heads,
                shapes.gdn_head_width, shapes.gdn_head_width]},
        "regions": {"history": weights.history, "recurrent": weights.recurrent},
        "schedules": {"stream": stream.report(), "verify_fusion_selected": super::super::super::gdn_fusion_schedule::verify_rows(2)?,
            "record_mode_M2": format!("{:?}", stream.record.as_ref().context("missing GDN record")?.mode(live_ninfer)),
            "position": "none", "record_ordinal_R": 0},
        "observations": {
            "input_A_B_row0": compare(&one.hidden, &two.hidden[..row_bytes], Encoding::Bf16)?,
            "input_A_R_row0": compare(&one.hidden, &recorded.hidden[..row_bytes], Encoding::Bf16)?,
            "input_B_R_both_rows": compare(&two.hidden, &recorded.hidden, Encoding::Bf16)?,
            "A2_B_same_two_tokens": persistent(sequential, two)?,
            "A2_R_same_two_tokens": persistent(sequential, recorded)?,
            "A_B_ONE_vs_TWO_recurrent_steps": compare(&one.recurrent, &two.recurrent, Encoding::Fp32)?,
            "A_R_ONE_vs_TWO_recurrent_steps": compare(&one.recurrent, &recorded.recurrent, Encoding::Fp32)?,
            "history_B": history_mapping([&base.history, &one.history, &two.history], shapes.gdn_qkv())?,
            "history_R": history_mapping([&base.history, &one.history, &recorded.history], shapes.gdn_qkv())?,
        },
        "full_recorded_marker_created": false, "disposable_cursors_advanced": false,
        "intermediate_arena_readback": false, "timing_claim": false,
        "sanitizer_claim": false, "native_mtp_admitted": false,
    }))
}

pub(super) fn paused(
    stream: &StreamForward<'_, '_, '_>,
    base: &Session<'_>,
    (tokens, wrong): ([u32; 2], &[u32]),
    controls: [&Capture; 4],
) -> Result<Value> {
    let weights = weights(stream)?;
    for rows in [1, 2] {
        admission::admit(stream, base, rows)?;
    }
    let initial = Capture::state(base, weights)?;
    let mut endpoints = Vec::new();
    let mut values = Vec::new();
    let mut second_initial = None;
    let mut fixture = None;
    for (index, (ids, recording)) in [
        (&tokens[..1], false),
        (&tokens[1..], false),
        (&tokens[..], false),
        (&tokens[..], true),
    ]
    .into_iter()
    .enumerate()
    {
        let source = if index == 1 {
            second_initial
                .as_ref()
                .context("missing drained first-step control")?
        } else {
            base
        };
        let mut session = source.fork(stream.context)?;
        stream.context.synchronize()?;
        let state = Capture::state(&session, weights)?;
        let expected = if index == 1 { controls[0] } else { &initial };
        ensure!(
            state.history == expected.history
                && state.recurrent == expected.recurrent
                && state.past == expected.past
                && state.poisoned == expected.poisoned,
            "paused initial state mismatch"
        );
        if index == 1 {
            ensure!(
                capture(stream, &session, 1)? == *controls[0],
                "paused A2 carried hidden or initial state mismatch"
            );
        }
        let destination = if index == 2 { Some(&mut fixture) } else { None };
        let (capture, operands) =
            observe_paused(stream, &mut session, (ids, recording, destination))?;
        endpoints.push(capture);
        values.push(operands);
        if index == 0 {
            let mut first = base.fork(stream.context)?;
            stream.context.synchronize()?;
            let endpoint = observe(stream, &mut first, (&tokens[..1], false))?;
            ensure!(
                endpoint == *controls[0],
                "independent drained A2 initial endpoint mismatch"
            );
            second_initial = Some(first);
        }
    }
    let endpoints: [&Capture; 4] = endpoints
        .iter()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("endpoint count"))?;
    let values: [&operands::Operands; 4] = values
        .iter()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow::anyhow!("operand count"))?;
    let mut report = operands::observations(controls, endpoints, values)?;
    let guards = std::array::from_fn(|index| controls[index] == endpoints[index]);
    let mut retained = None;
    report["same_operand_control"] =
        same_capture::report(stream, fixture, (&initial, controls), guards, &mut retained);
    report["suffix_causality_control"] = same_fixture::checks::guarded(
        guards,
        (|| {
            for control in controls {
                same_fixture::finite(&control.hidden, 2)?;
                same_fixture::finite(&control.history, 2)?;
                same_fixture::finite(&control.recurrent, 4)?;
            }
            suffix_capture::run(stream, base, (tokens, wrong, retained))
        })(),
    );
    report["scheduling_perturbed"] = json!(true);
    report["pause"] = json!(
        "preparation drain and synchronous host readbacks before record_layer; continuation drain"
    );
    Ok(report)
}
