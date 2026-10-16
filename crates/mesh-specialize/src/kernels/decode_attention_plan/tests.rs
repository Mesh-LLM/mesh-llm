use super::*;
use std::ffi::OsStr;

const LENGTHS: [(usize, usize, usize); 13] = [
    (1, 1, 1),
    (16, 1, 1),
    (17, 1, 2),
    (31, 1, 2),
    (32, 1, 2),
    (33, 1, 3),
    (106, 2, 7),
    (512, 8, 32),
    (2048, 32, 85),
    (8192, 85, 85),
    (32768, 85, 85),
    (40960, 85, 85),
    (262144, 85, 85),
];

fn interval(past: usize, max_length: usize) -> ReplayInterval {
    ReplayInterval {
        past,
        capacity: 40960,
        max_length,
    }
}

#[test]
fn selector_parses_default_and_explicit_kernels() {
    let values = [
        (None, Schedule::Default),
        (Some("v1"), Schedule::V1),
        (Some("v2"), Schedule::V2),
    ];
    for (value, expected) in values {
        let selected = Schedule::parse(value.map(OsStr::new)).unwrap();
        assert_eq!(selected, expected);
    }
}

#[test]
fn defaults_to_v2_when_kv_is_bf16() {
    let schedule = Schedule::parse(None).unwrap();
    let kernel = schedule.resolve(KvDtype::Bf16).unwrap();
    assert_eq!(kernel, Kernel::V2);
}

#[test]
fn defaults_to_v1_without_error_when_kv_is_fp8() {
    let schedule = Schedule::parse(None).unwrap();
    let kernel = schedule.resolve(KvDtype::Fp8).unwrap();
    assert_eq!(kernel, Kernel::V1);
}

#[test]
fn explicit_v1_restores_prior_kernel_for_both_kv_types() {
    let schedule = Schedule::parse(Some(OsStr::new("v1"))).unwrap();
    for kv in [KvDtype::Bf16, KvDtype::Fp8] {
        let kernel = schedule.resolve(kv).unwrap();
        assert_eq!(kernel, Kernel::V1);
    }
}

#[test]
fn explicit_v2_requires_bf16_kv() {
    let schedule = Schedule::parse(Some(OsStr::new("v2"))).unwrap();
    assert_eq!(schedule.resolve(KvDtype::Bf16).unwrap(), Kernel::V2);
    assert!(schedule.resolve(KvDtype::Fp8).is_err());
}

#[test]
fn selector_rejects_malformed_values() {
    let values = ["", "V1", "V2", "v2 ", " v1", "on", "off", "v3", "v1\nv2"];
    for value in values {
        let selected = Schedule::parse(Some(OsStr::new(value)));
        assert!(selected.is_err(), "accepted {value:?}");
    }
}

#[cfg(unix)]
#[test]
fn selector_rejects_non_unicode_when_present() {
    use std::os::unix::ffi::OsStrExt;
    let value = OsStr::from_bytes(b"v2\xff");
    let selected = Schedule::parse(Some(value));
    assert!(selected.is_err());
}

#[test]
fn selection_is_fixed_when_a_later_read_would_differ() {
    let cache = OnceLock::new();
    let first = fixed_selection(&cache, || Schedule::parse(Some(OsStr::new("v2")))).unwrap();
    let second = fixed_selection(&cache, || panic!("selector read twice")).unwrap();
    assert_eq!((first, second), (Schedule::V2, Schedule::V2));
}

#[test]
fn invalid_selection_stays_rejected_when_a_later_read_would_succeed() {
    let cache = OnceLock::new();
    let first = fixed_selection(&cache, || Schedule::parse(Some(OsStr::new("invalid"))));
    let second = fixed_selection(&cache, || panic!("failed selector read twice"));
    assert!(first.is_err() && second.is_err());
}

#[test]
fn workspace_obeys_documented_lower_bound_when_length_crosses_tiles() {
    for (length, v1_slots, v2_slots) in LENGTHS {
        for (kernel, slots) in [(Kernel::V1, v1_slots), (Kernel::V2, v2_slots)] {
            let interval = ReplayInterval {
                capacity: 262144,
                ..interval(length - 1, length)
            };
            let plan = Plan::new(kernel, interval).unwrap();
            let launch = plan.launch_plan();
            assert_eq!(launch.split_slots, slots);
            assert_eq!(launch.workspace_bytes, 24 * slots * 258 * 4);
            assert_eq!(launch.partial_grid, [4, u32::try_from(slots).unwrap(), 1]);
            assert_eq!(launch.reduce_grid, [24, 1, 1]);
        }
    }
}

#[test]
fn v1_keeps_existing_plan_when_decode_is_disabled() {
    for (length, _, _) in LENGTHS {
        let base =
            super::super::attention_v2_plan::Plan::new(1, length - 1, 262144, length).unwrap();
        let interval = ReplayInterval {
            capacity: 262144,
            ..interval(length - 1, length)
        };
        let plan = Plan::new(Kernel::V1, interval).unwrap();
        assert_eq!(plan.dimensions(), base.dimensions());
        assert_eq!(plan.launch_plan().workspace_bytes, base.workspace_bytes);
        assert_eq!(plan.partial_kernel(Position::Eager), base.partial_kernel());
        assert_eq!(
            plan.partial_kernel(Position::Device),
            "attention_split_decode_bf16_position"
        );
    }
}

#[test]
fn v2_selects_both_existing_entries_when_enabled() {
    let interval = interval(16, 40960);
    let plan = Plan::new(Kernel::V2, interval).unwrap();
    assert_eq!(
        plan.partial_kernel(Position::Eager),
        "attention_split_fine_bf16_v2"
    );
    assert_eq!(
        plan.partial_kernel(Position::Device),
        "attention_split_fine_bf16_v2_position"
    );
    assert_eq!(plan.partial_block(), [192, 1, 1]);
    assert_eq!(plan.reduce_kernel(), "attention_split_reduce_bf16");
    assert_eq!(plan.reduce_block(), [256, 1, 1]);
    assert_eq!(plan.dimensions(), [1, 24, 4, 256, 16, 40960, 85]);
}

#[test]
fn replay_stride_is_stable_when_positions_cross_boundaries() {
    for kernel in [Kernel::V1, Kernel::V2] {
        let interval = interval(0, 40960);
        let plan = Plan::new(kernel, interval).unwrap();
        for (length, _, _) in LENGTHS
            .into_iter()
            .filter(|&(length, _, _)| length <= 40960)
        {
            let active = plan.active_splits(length - 1).unwrap();
            let keys = match kernel {
                Kernel::V1 => 64,
                Kernel::V2 => 32,
            };
            assert_eq!(active, length.div_ceil(keys).min(85));
            assert_eq!(plan.launch_plan().split_slots, 85);
            assert_eq!(plan.launch_plan().workspace_bytes, 24 * 85 * 258 * 4);
        }
    }
}

#[test]
fn extra_v2_slots_are_inactive_when_contract_exceeds_partition_count() {
    let interval = interval(16, 33);
    let plan = Plan::new(Kernel::V2, interval).unwrap();
    assert_eq!(plan.launch_plan().split_slots, 3);
    assert_eq!(plan.active_splits(16).unwrap(), 1);
    assert_eq!(plan.active_splits(32).unwrap(), 2);
}

#[test]
fn prompt_boundaries_include_the_new_decode_key() {
    for (prompt, _, _) in LENGTHS.into_iter().filter(|&(prompt, _, _)| prompt < 40960) {
        for kernel in [Kernel::V1, Kernel::V2] {
            let interval = interval(prompt, prompt + 1);
            let plan = Plan::new(kernel, interval).unwrap();
            let keys = match kernel {
                Kernel::V1 => 64,
                Kernel::V2 => 16,
            };
            assert_eq!(
                plan.launch_plan().split_slots,
                (prompt + 1).div_ceil(keys).min(85)
            );
            assert_eq!(plan.dimensions()[4], u32::try_from(prompt).unwrap());
        }
    }
}

#[test]
fn plan_rejects_bad_bounds_when_constructed() {
    let intervals = [
        interval(usize::MAX, 40960),
        interval(40960, 40960),
        ReplayInterval {
            capacity: 0,
            ..interval(0, 1)
        },
        ReplayInterval {
            capacity: 262145,
            ..interval(0, 1)
        },
        interval(0, 40961),
        interval(17, 17),
        interval(0, 0),
    ];
    for kernel in [Kernel::V1, Kernel::V2] {
        for interval in intervals {
            let plan = Plan::new(kernel, interval);
            assert!(plan.is_err(), "accepted {interval:?}");
        }
    }
}

#[test]
fn replay_rejects_positions_outside_frozen_interval() {
    for kernel in [Kernel::V1, Kernel::V2] {
        let interval = interval(16, 33);
        let plan = Plan::new(kernel, interval).unwrap();
        for past in [0, 15, 33, 40960, usize::MAX] {
            let active = plan.active_splits(past);
            assert!(active.is_err(), "accepted {past}");
        }
    }
}
