use super::{
    same_fixture::{Fixture, checks::Results, suffix},
    *,
};

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    base: &Session<'_>,
    (tokens, wrong, retained): ([u32; 2], &[u32], Option<(Fixture, Results)>),
) -> Result<Value> {
    suffix::admit(tokens, wrong)?;
    let (given, results) = retained.context("G controls or scratch execution invalid")?;
    admission::admit(stream, base, 2)?;
    let initial = Capture::state(base, weights(stream)?)?;
    let mut controls = Vec::new();
    for recording in [false, true] {
        let mut session = base.fork(stream.context)?;
        stream.context.synchronize()?;
        ensure!(
            Capture::state(&session, weights(stream)?)? == initial,
            "W initial fork mismatch"
        );
        controls.push(observe(stream, &mut session, (wrong, recording))?);
    }
    let mut session = base.fork(stream.context)?;
    stream.context.synchronize()?;
    ensure!(
        Capture::state(&session, weights(stream)?)? == initial,
        "W paused fork mismatch"
    );
    let mut fixture = None;
    let (endpoint, _) = observe_paused(stream, &mut session, (wrong, false, Some(&mut fixture)))?;
    suffix::endpoints([&controls[0], &controls[1]], &endpoint)?;
    ensure!(
        endpoint.past == initial.past && endpoint.poisoned == initial.poisoned,
        "W cursor or poison changed"
    );
    let mut fixture = fixture.context("missing live W fixture")?;
    ensure!(
        fixture.state == initial.recurrent,
        "W preparation changed S0"
    );
    fixture.history = initial.history;
    let outputs = same_launch::run(stream, &fixture)?;
    let closure = outputs.classify(&fixture, [&controls[0].recurrent, &controls[1].recurrent])?;
    let mut report = suffix::compare([(&given, &results), (&fixture, &outputs)], true)?;
    report["G_tokens"] = json!(tokens);
    report["W_verify_input_depth1_accepted0"] = json!(wrong);
    report["W_endpoint_guards"] = json!([true, true]);
    report["W_unrecorded_endpoint"] = controls[0].report(wrong)?;
    report["W_recorded_endpoint"] = controls[1].report(wrong)?;
    report["W_paused_endpoint"] = endpoint.report(wrong)?;
    report["W_same_operand_control"] = closure;
    report["W_fixture"] = fixture.report();
    report["W_raw_results"] = outputs.report();
    report["G_retention"] =
        json!("same_operand_control.fixture and raw_results, unchanged lossless arrays");
    report["O1_operands"] = json!("M2-prepared operands, not production M1 preparation");
    report["native_mtp_admitted"] = json!(false);
    Ok(report)
}
