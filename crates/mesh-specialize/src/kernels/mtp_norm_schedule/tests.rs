use super::*;
use std::cell::Cell;

fn shape(width: usize) -> Shape {
    Shape {
        rows: 2,
        width,
        epsilon: 1e-6,
    }
}

fn embedding(pointers: [u64; 6]) -> Operands {
    let [table, tokens, weight, residual, normalized, unrounded] = pointers;
    Operands::Embedding {
        table,
        tokens,
        weight,
        residual,
        normalized,
        unrounded,
    }
}

fn residual(pointers: [u64; 6]) -> Operands {
    let [residual, branch, weight, sum, normalized, unrounded] = pointers;
    Operands::Residual {
        residual,
        branch,
        weight,
        sum,
        normalized,
        unrounded,
    }
}

const POINTERS: [u64; 6] = [0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000];

#[test]
fn legacy_when_selection_is_absent_or_explicit() {
    for value in [None, Some(OsStr::new("legacy"))] {
        let choice = Kernel::parse(value).unwrap();

        let launch = choice
            .parameters(shape(3))
            .unwrap()
            .launch(embedding(POINTERS))
            .unwrap();

        assert_eq!(choice, Kernel::Legacy);
        assert_eq!(launch.entry(), "embedding_norm_bf16");
        assert_eq!(launch.block(), [256, 1, 1]);
        assert_eq!(launch.raw_output(), RawOutput::Written);
    }
}

#[test]
fn v2_symbols_and_geometry_when_enabled() {
    let choice = Kernel::parse(Some(OsStr::new("v2"))).unwrap();
    for (operands, expected) in [
        (embedding(POINTERS), "embedding_norm_bf16_v2"),
        (residual(POINTERS), "residual_norm_bf16_v2"),
    ] {
        let launch = choice
            .parameters(shape(5120))
            .unwrap()
            .launch(operands)
            .unwrap();

        assert_eq!(launch.entry(), expected);
        assert_eq!(launch.block(), [512, 1, 1]);
        assert_eq!(launch.grid(), [2, 1, 1]);
        assert_eq!(launch.pointers(), POINTERS);
        assert_eq!(launch.width(), 5120);
        assert_eq!(launch.epsilon().to_bits(), 1e-6_f32.to_bits());
        assert_eq!(launch.raw_output(), RawOutput::Ignored);
    }
}

#[test]
fn legacy_residual_symbol_when_explicit() {
    let plan = Kernel::Legacy.parameters(shape(32768)).unwrap();

    let launch = plan.launch(residual(POINTERS)).unwrap();

    assert_eq!(launch.entry(), "residual_norm_bf16");
    assert_eq!(launch.block(), [256, 1, 1]);
}

#[test]
fn width_admission_when_at_boundaries() {
    for (width, legacy, v2) in [
        (0, false, false),
        (1, true, false),
        (2, true, true),
        (3, true, false),
        (6144, true, true),
        (6145, true, false),
        (32768, true, false),
        (32769, false, false),
        (usize::MAX, false, false),
    ] {
        let outcomes =
            [Kernel::Legacy, Kernel::V2].map(|kernel| kernel.parameters(shape(width)).is_ok());

        assert_eq!(outcomes, [legacy, v2], "width {width}");
    }
}

#[test]
fn rejected_when_epsilon_is_invalid() {
    for kernel in [Kernel::Legacy, Kernel::V2] {
        for epsilon in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let input = Shape {
                epsilon,
                ..shape(2)
            };

            let result = kernel.parameters(input);

            assert!(matches!(result, Err(Error::Epsilon)));
        }
    }
}

#[test]
fn rejected_when_row_count_is_invalid() {
    for rows in [0, 2049, usize::MAX] {
        let input = Shape { rows, ..shape(2) };

        let result = Kernel::Legacy.parameters(input);

        assert!(matches!(result, Err(Error::Rows)));
    }
}

#[test]
fn rejected_when_selection_is_malformed_unicode() {
    for input in ["", "V2", " v2", "v2 ", "v2\n", "on", "lé gacy", "ｖ２"] {
        let value = OsStr::new(input);

        let result = Kernel::parse(Some(value));

        assert_eq!(result, Err(Error::UnknownSelection));
    }
}

#[cfg(unix)]
#[test]
fn rejected_when_selection_is_non_unicode() {
    use std::os::unix::ffi::OsStrExt;
    let value = OsStr::from_bytes(b"v2\xff");

    let result = Kernel::parse(Some(value));

    assert_eq!(result, Err(Error::NonUnicodeSelection));
}

#[test]
fn choice_remains_fixed_when_reader_changes() {
    for initial in [None, Some("legacy"), Some("v2"), Some("bad")] {
        let cache = OnceLock::new();
        let reads = Cell::new(0);
        let expected = Kernel::parse(initial.map(OsStr::new));
        let first = fixed_choice(&cache, || {
            reads.set(reads.get() + 1);
            initial.map(OsString::from)
        });

        let second = fixed_choice(&cache, || {
            reads.set(reads.get() + 1);
            Some(OsString::from("v2"))
        });

        assert_eq!(first, expected);
        assert_eq!(second, expected);
        assert_eq!(reads.get(), 1);
    }
}

#[cfg(unix)]
#[test]
fn failure_remains_fixed_when_non_unicode_is_replaced() {
    use std::os::unix::ffi::OsStringExt;
    let cache = OnceLock::new();
    let first = fixed_choice(&cache, || Some(OsString::from_vec(vec![0xff])));

    let second = fixed_choice(&cache, || Some(OsString::from("legacy")));

    assert_eq!(first, Err(Error::NonUnicodeSelection));
    assert_eq!(second, first);
}

#[test]
fn v2_rejects_when_any_dereferenced_bf16_operand_is_only_two_byte_aligned() {
    for make in [embedding, residual] {
        for index in 0..5 {
            let mut pointers = POINTERS;
            pointers[index] += 2;
            let plan = Kernel::V2.parameters(shape(2)).unwrap();

            let result = plan.launch(make(pointers));

            assert!(matches!(result, Err(Error::Address { alignment: 4, .. })));
        }
    }
}

#[test]
fn legacy_accepts_when_bf16_operands_are_only_two_byte_aligned() {
    let pointers = [0x10002, 0x20000, 0x30002, 0x40002, 0x50002, 0x60000];
    let plan = Kernel::Legacy.parameters(shape(3)).unwrap();

    let result = plan.launch(embedding(pointers));

    assert!(result.is_ok());
}

#[test]
fn raw_slot_is_ignored_only_when_v2_is_selected() {
    for make in [embedding, residual] {
        for raw in [0, 1, u64::MAX] {
            let mut pointers = POINTERS;
            pointers[5] = raw;

            let results = [Kernel::Legacy, Kernel::V2].map(|kernel| {
                kernel
                    .parameters(shape(2))
                    .unwrap()
                    .launch(make(pointers))
                    .is_ok()
            });

            assert_eq!(results, [false, true]);
        }
    }
}

#[test]
fn rejected_when_dereferenced_address_is_null_misaligned_or_overflows() {
    for kernel in [Kernel::Legacy, Kernel::V2] {
        for make in [embedding, residual] {
            for index in 0..5 {
                for address in [0, 1, u64::MAX - 3] {
                    let mut pointers = POINTERS;
                    pointers[index] = address;

                    let result = kernel.parameters(shape(2)).unwrap().launch(make(pointers));

                    assert!(result.is_err(), "{kernel:?} slot {index} address {address}");
                }
            }
        }
    }
}
