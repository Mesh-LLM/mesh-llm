use super::*;

fn fixture() -> (Span, Vec<Layer>) {
    let session = Span {
        start: 256,
        bytes: LAYERS * (STATE + HISTORY),
    };
    let layers = (0..LAYERS)
        .map(|ordinal| {
            let physical = ordinal + ordinal / 3;
            let start = session.start + u64::try_from(ordinal * (STATE + HISTORY)).unwrap();
            Layer {
                physical,
                ordinal,
                session,
                history_name: format!("layers.{physical:02}.gdn.history"),
                recurrent_name: format!("layers.{physical:02}.gdn.recurrent"),
                history: Span {
                    start,
                    bytes: HISTORY,
                },
                recurrent: Span {
                    start: start + u64::try_from(HISTORY).unwrap(),
                    bytes: STATE,
                },
            }
        })
        .collect();
    (session, layers)
}

#[test]
fn mapping_accepts_complete_independent_physical_bijection() {
    let (session, layers) = fixture();
    let result = mapping(&layers, session);
    assert!(result.is_ok());
}

#[test]
fn mapping_rejects_missing_duplicate_and_out_of_order_layers() {
    let (session, layers) = fixture();
    let mut variants = [layers.clone(), layers.clone(), layers];
    variants[0].pop();
    variants[1][1] = variants[1][0].clone();
    variants[2].swap(0, 1);
    let results = variants.map(|layers| mapping(&layers, session));
    assert!(results.iter().all(Result::is_err));
}

#[test]
fn mapping_rejects_wrong_named_state_and_session_identity() {
    let (session, layers) = fixture();
    let mut variants = [layers.clone(), layers.clone(), layers.clone(), layers];
    variants[0][1].history_name = "layers.00.gdn.history".to_owned();
    variants[1][1].recurrent_name = "layers.02.gdn.recurrent".to_owned();
    variants[2][1].session.start += 256;
    variants[3][1].physical = 3;
    let results = variants.map(|layers| mapping(&layers, session));
    assert!(results.iter().all(Result::is_err));
}

#[test]
fn mapping_rejects_extents_alignment_and_aliased_destinations() {
    let (session, layers) = fixture();
    let mut variants = [layers.clone(), layers.clone(), layers.clone(), layers];
    variants[0][0].history.bytes -= 2;
    variants[1][0].recurrent.start += 4;
    variants[2][1].history.start = variants[2][0].history.start;
    variants[3][0].history.start = variants[3][0].recurrent.start;
    let results = variants.map(|layers| mapping(&layers, session));
    assert!(results.iter().all(Result::is_err));
}

#[test]
fn source_range_rejects_overflow_empty_and_outside_allocation() {
    let owner = Span {
        start: 256,
        bytes: 512,
    };
    let sources = [
        Span {
            start: u64::MAX,
            bytes: 2,
        },
        Span {
            start: 256,
            bytes: 0,
        },
        Span {
            start: 255,
            bytes: 4,
        },
        Span {
            start: 768,
            bytes: 4,
        },
    ];
    let results = sources.map(|source| owner.contains(source));
    assert!(results.iter().all(Result::is_err));
}

fn written(layout: &Layout) -> Vec<u8> {
    let mut bytes = vec![255; layout.stride];
    for (offset, size) in layout.offsets.iter().zip(SIZES) {
        bytes[*offset..*offset + size].fill(0);
    }
    bytes
}

#[test]
fn full_capture_accepts_finite_writes_and_preserved_guards() {
    let layout = Layout::new().unwrap();
    let bytes = written(&layout);
    let result = layout.check_layer(&bytes);
    assert!(result.is_ok());
    assert!(layout.bytes + 49152 <= LIMIT);
    assert!(
        layout
            .offsets
            .iter()
            .all(|offset| offset.is_multiple_of(256))
    );
}

#[test]
fn each_required_plane_rejects_unwritten_poison() {
    let layout = Layout::new().unwrap();
    for (index, offset) in layout.offsets.iter().enumerate() {
        let mut bytes = written(&layout);
        bytes[*offset..*offset + WORDS[index]].fill(255);
        let result = layout.check_layer(&bytes);
        assert!(result.is_err(), "{}", NAMES[index]);
    }
}

#[test]
fn guards_and_padding_reject_overwrites() {
    let layout = Layout::new().unwrap();
    for offset in [
        0,
        layout.offsets[0] - 1,
        layout.offsets[5] + SIZES[5],
        layout.stride - 1,
    ] {
        let mut bytes = written(&layout);
        bytes[offset] = 0;
        let result = layout.check_layer(&bytes);
        assert!(result.is_err());
    }
}

#[test]
fn finite_check_rejects_nonfinite_bf16_fp32_and_partial_words() {
    let values = [
        (&[0, 128, 128, 127][..], 4),
        (&[128, 127][..], 2),
        (&[0][..], 2),
    ];
    let results = values.map(|(bytes, width)| finite(bytes, width));
    assert!(results.iter().all(Result::is_err));
}

#[test]
fn sequence_rejects_missing_and_repeated_boundaries() {
    let mut sequence = Sequence::default();
    sequence.accept(0, Phase::Pre).unwrap();
    let repeated = sequence.accept(0, Phase::Pre);
    assert!(repeated.is_err());
    assert!(sequence.accept(0, Phase::Readout).is_err());
    assert!(sequence.complete().is_err());
}

#[test]
fn sequence_requires_every_layer_before_completion() {
    let mut sequence = Sequence::default();
    for ordinal in 0..LAYERS {
        for phase in [Phase::Pre, Phase::Inputs, Phase::Readout] {
            sequence.accept(ordinal, phase).unwrap();
        }
    }
    let result = sequence.complete();
    assert!(result.is_ok());
    assert!(sequence.accept(48, Phase::Pre).is_err());
}
