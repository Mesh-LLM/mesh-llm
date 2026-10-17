use super::{
    Capture, StreamForward,
    same_fixture::{Fixture, INPUT_ROWS, checks},
};
use crate::kernels::cuda::resident_model::Session;
use anyhow::{Context as _, Result};
use serde_json::{Value, json};

pub(super) fn read(stream: &StreamForward<'_, '_, '_>, session: &Session<'_>) -> Result<Fixture> {
    let slots = &stream.slots.gdn;
    let pointers = [
        slots.q,
        slots.k,
        slots.conv[1],
        slots.gates[0],
        slots.gates[2],
    ];
    let inputs = pointers
        .into_iter()
        .zip(INPUT_ROWS)
        .map(|(pointer, stride)| {
            let range = super::operands::range(
                stream.arena.pointer(),
                stream.arena.len(),
                pointer,
                2 * stride,
            )?;
            let mut bytes = vec![0; range.len()];
            stream.arena.download_at(range.start, &mut bytes)?;
            Ok(bytes)
        })
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| anyhow::anyhow!("fixture input count"))?;
    let prepared = Capture::state(session, super::weights(stream)?)?;
    Ok(Fixture {
        inputs,
        state: prepared.recurrent,
        history: Vec::new(),
        prepared_history: prepared.history,
    })
}

pub(super) fn report(
    stream: &StreamForward<'_, '_, '_>,
    fixture: Option<Fixture>,
    (base, controls): (&Capture, [&Capture; 4]),
    guards: [bool; 4],
    retained_result: &mut Option<(Fixture, checks::Results)>,
) -> Value {
    if !guards.into_iter().all(|equal| equal) {
        return checks::guarded(guards, Ok(Value::Null));
    }
    let result = (|| {
        let mut fixture = fixture.context("missing live B fixture")?;
        anyhow::ensure!(fixture.state == base.recurrent, "B preparation changed S0");
        fixture.history.clone_from(&base.history);
        let retained = fixture.report();
        let execution = super::same_launch::run(stream, &fixture);
        let mut report = match execution {
            Ok(results) => {
                let classification =
                    results.classify(&fixture, [&controls[2].recurrent, &controls[3].recurrent]);
                let mut report = checks::guarded(guards, classification);
                report["raw_results"] = results.report();
                if report["status"] != "INVALID" {
                    *retained_result = Some((fixture, results));
                }
                report
            }
            Err(error) => checks::guarded(guards, Err(error)),
        };
        report["fixture"] = retained;
        report["scope"] = json!("same-operand layer00 partition/record/prefix closure only");
        report["tokens"] = json!("[pending,g1], not strict accepted0 [pending,wrong]");
        report["native_mtp_admitted"] = json!(false);
        Ok(report)
    })();
    checks::guarded(guards, result)
}
