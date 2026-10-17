use super::*;

pub(super) fn run(
    stream: &StreamForward<'_, '_, '_>,
    base: &Session<'_>,
    tokens: [u32; 2],
    controls: [&Capture; 4],
) -> Result<Value> {
    for rows in [1, 2] {
        admission::admit(stream, base, rows)?;
        for pointer in [stream.slots.hidden, stream.slots.gdn.norm.out] {
            operands::range(
                stream.arena.pointer(),
                stream.arena.len(),
                pointer,
                rows * 10240,
            )?;
        }
    }
    let initial = Capture::state(base, weights(stream)?)?;
    let mut endpoints = Vec::new();
    let mut values = Vec::new();
    for (index, (ids, recording)) in [
        (&tokens[..1], false),
        (&tokens[1..], false),
        (&tokens[..], false),
        (&tokens[..], true),
    ]
    .into_iter()
    .enumerate()
    {
        let mut source = base.fork(stream.context)?;
        stream.context.synchronize()?;
        ensure!(
            Capture::state(&source, weights(stream)?)? == initial,
            "normalization independent source differs from base"
        );
        let expected = if index == 1 {
            ensure!(
                observe(stream, &mut source, (&tokens[..1], false))? == *controls[0],
                "normalization A2 uninterrupted initial endpoint mismatch"
            );
            controls[0]
        } else {
            &initial
        };
        let mut session = source.fork(stream.context)?;
        stream.context.synchronize()?;
        let mut state = Capture::state(&session, weights(stream)?)?;
        if index == 1 {
            state = capture(stream, &session, 1)?;
        }
        ensure!(state == *expected, "normalization initial fork mismatch");
        let (endpoint, value) = observe_normalization(stream, &mut session, (ids, recording))?;
        endpoints.push(endpoint);
        values.push(value);
    }
    normalization_values::observations(
        controls,
        endpoints
            .iter()
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("normalization endpoint count"))?,
        values
            .iter()
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("normalization capture count"))?,
    )
}

fn observe_normalization(
    stream: &StreamForward<'_, '_, '_>,
    session: &mut Session<'_>,
    (tokens, recording): (&[u32], bool),
) -> Result<(Capture, normalization_values::Capture)> {
    let rows = tokens.len();
    admission::admit(stream, session, rows)?;
    let token_bytes: Vec<_> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    let active = stream.stream.enter()?;
    // SAFETY: Admission bounds tokens; storage and arena remain live through the unconditional drain.
    let upload = unsafe { active.copy_from_host(stream.slots.tokens, &token_bytes) };
    // SAFETY: Borrowed weights, arena, session, record and workspace owners outlive both drains.
    let mut enqueue = unsafe { Enqueue::new(&active, &stream.kernels) };
    enqueue.tma = stream.swiglu_tma.as_ref();
    enqueue.fp8_tma = stream.fp8_tma.as_ref();
    enqueue.fp8_swiglu_tma = stream.fp8_swiglu_tma.as_ref();
    let mut first = None;
    let normalized = (|| {
        upload?;
        if recording {
            enqueue.record = Some((stream.record.as_ref().context("missing GDN record")?, 0));
        }
        layers::entry(&enqueue, &stream.bound, &stream.slots, &stream.shapes, rows)?;
        first = selected_path::normalization(&enqueue, stream, session, rows)?;
        Ok(())
    })();
    let drained = active.synchronize();
    drop(active);
    complete(normalized, drained)?;
    let mut bytes = [vec![0; rows * 10240], vec![0; rows * 10240]];
    for (pointer, output) in [stream.slots.hidden, stream.slots.gdn.norm.out]
        .into_iter()
        .zip(&mut bytes)
    {
        let range = operands::range(
            stream.arena.pointer(),
            stream.arena.len(),
            pointer,
            output.len(),
        )?;
        stream.arena.download_at(range.start, output)?;
    }
    let value = normalization_values::Capture::new(rows, bytes)?;
    let active = stream.stream.enter()?;
    // SAFETY: All referenced owners and input storage remain live through the continuation drain.
    let mut enqueue = unsafe { Enqueue::new(&active, &stream.kernels) };
    enqueue.tma = stream.swiglu_tma.as_ref();
    enqueue.fp8_tma = stream.fp8_tma.as_ref();
    enqueue.fp8_swiglu_tma = stream.fp8_swiglu_tma.as_ref();
    let continued = (|| {
        if recording {
            enqueue.record = Some((stream.record.as_ref().context("missing GDN record")?, 0));
        }
        selected_path::after_normalization(&enqueue, stream, session, (rows, first))?;
        selected_path::continuation(&enqueue, stream, session, rows)
    })();
    let drained = active.synchronize();
    drop(active);
    complete(continued, drained)?;
    Ok((capture(stream, session, rows)?, value))
}
