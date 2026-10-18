use super::{Capture, Layer, Layout, Sequence, Span, StreamForward};
use crate::kernels::{
    cuda::{driver::Buffer, resident_model::Session},
    stream_verify_check::recovery_capture_contract::{HISTORY, LIMIT, STATE, mapping},
};
use anyhow::{Result, ensure};
use std::cell::RefCell;

pub(super) fn bind<'ctx>(
    stream: &StreamForward<'_, '_, 'ctx>,
    session: &Session<'ctx>,
) -> Result<Capture<'ctx>> {
    let (start, bytes) = session.state.extent();
    let owner = Span { start, bytes };
    let mut layers = Vec::new();
    for (physical, layer) in stream.bound.layers.iter().enumerate() {
        if let super::super::super::weights::Block::Gdn(weights) = &layer.block {
            layers.push(Layer {
                physical,
                ordinal: layers.len(),
                session: owner,
                history_name: weights.history.clone(),
                recurrent_name: weights.recurrent.clone(),
                history: Span {
                    start: session.state.pointer(&weights.history, HISTORY)?,
                    bytes: HISTORY,
                },
                recurrent: Span {
                    start: session.state.pointer(&weights.recurrent, STATE)?,
                    bytes: STATE,
                },
            });
        }
    }
    mapping(&layers, owner)?;
    let slots = &stream.slots.gdn;
    let pointers = [
        slots.q,
        slots.k,
        slots.conv[1],
        slots.gates[0],
        slots.gates[2],
        slots.recurrent[0],
        slots.recurrent[1],
        slots.qkv.values,
    ];
    let sizes = [16384, 16384, 40960, 192, 384, 24576, 49152, 40960];
    let sources = std::array::from_fn(|index| Span {
        start: pointers[index],
        bytes: sizes[index],
    });
    let arena = Span {
        start: stream.arena.pointer(),
        bytes: stream.arena.len(),
    };
    for source in sources {
        arena.contains(source)?;
        ensure!(source.start.is_multiple_of(16), "unaligned capture source");
    }
    for output in &sources[5..7] {
        for input in &sources[..5] {
            output.disjoint(*input)?;
        }
        for input in [
            Span {
                start: slots.z.values,
                bytes: 24576,
            },
            Span {
                start: stream.slots.hidden,
                bytes: stream.max_rows * 10240,
            },
            Span {
                start: stream.slots.row_ids,
                bytes: stream.max_rows * 4,
            },
        ] {
            output.disjoint(input)?;
        }
    }
    sources[5].disjoint(sources[6])?;
    let layout = Layout::new()?;
    ensure!(
        layout.bytes + 49152 <= LIMIT,
        "capture plus poison allocation exceeds cap"
    );
    let buffer = Buffer::new(stream.context, layout.bytes)?;
    let destination = Span {
        start: buffer.pointer(),
        bytes: buffer.len(),
    };
    ensure!(
        destination.start.is_multiple_of(256),
        "unaligned capture allocation"
    );
    destination.disjoint(owner)?;
    destination.disjoint(arena)?;
    let poison_buffer = Buffer::new(stream.context, 49152)?;
    let poison = vec![255; 1024 * 1024];
    poison_buffer.upload(&poison[..49152])?;
    for offset in (0..layout.bytes).step_by(poison.len()) {
        buffer.upload_at(offset, &poison[..(layout.bytes - offset).min(poison.len())])?;
    }
    stream.context.synchronize()?;
    Ok(Capture {
        buffer,
        layout,
        layers,
        sources,
        poison: poison_buffer,
        sequence: RefCell::new(Sequence::default()),
    })
}
