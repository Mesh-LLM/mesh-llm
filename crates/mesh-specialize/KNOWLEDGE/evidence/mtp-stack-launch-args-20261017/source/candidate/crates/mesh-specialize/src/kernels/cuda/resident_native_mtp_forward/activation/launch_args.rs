//! Native MTP activation ABI slots. Only caller-owned storage is addressed here;
//! callers keep it live and unmoved until synchronous launch ingestion returns.

use std::{ffi::c_void, ptr::from_mut};

pub(super) fn activation(pointers: &mut [u64; 3], count: &mut u32) -> [*mut c_void; 4] {
    let [left, right, output] = pointers;
    [
        from_mut(left).cast(),
        from_mut(right).cast(),
        from_mut(output).cast(),
        from_mut(count).cast(),
    ]
}

pub(super) fn paired(
    pointers: &mut [u64; 2],
    count: &mut u32,
    width: &mut u32,
) -> [*mut c_void; 4] {
    let [input, output] = pointers;
    [
        from_mut(input).cast(),
        from_mut(output).cast(),
        from_mut(count).cast(),
        from_mut(width).cast(),
    ]
}

pub(super) fn gather(pointers: &mut [u64; 2], words: &mut [u32; 6]) -> [*mut c_void; 8] {
    let [input, output] = pointers;
    let [count, width, stride, first, second, split] = words;
    [
        from_mut(input).cast(),
        from_mut(output).cast(),
        from_mut(count).cast(),
        from_mut(width).cast(),
        from_mut(stride).cast(),
        from_mut(first).cast(),
        from_mut(second).cast(),
        from_mut(split).cast(),
    ]
}

pub(super) fn concat(pointers: &mut [u64; 3], words: &mut [u32; 2]) -> [*mut c_void; 5] {
    let [left, right, output] = pointers;
    let [count, width] = words;
    [
        from_mut(left).cast(),
        from_mut(right).cast(),
        from_mut(output).cast(),
        from_mut(count).cast(),
        from_mut(width).cast(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn ingest<const POINTERS: usize, const WORDS: usize>(
        arguments: &mut [*mut c_void],
    ) -> ([u64; POINTERS], [u32; WORDS]) {
        assert_eq!(arguments.len(), POINTERS + WORDS);
        let pointers = std::array::from_fn(|index| {
            // SAFETY: Each test supplies live u64 storage in the pointer slots.
            unsafe { arguments[index].cast::<u64>().read() }
        });
        let words = std::array::from_fn(|index| {
            // SAFETY: Each test supplies live u32 storage after the pointer slots.
            unsafe { arguments[POINTERS + index].cast::<u32>().read() }
        });
        (pointers, words)
    }

    #[test]
    fn activation_ingests_three_device_pointers_then_count() {
        for seed in 1..=32_u32 {
            let mut pointers = [
                0x1234_5678_0000_0000 + u64::from(seed),
                0xabcd_ef01_0000_0000,
                u64::MAX,
            ];
            let mut count = seed * 17;
            let expected = (pointers, [count]);

            let mut arguments = activation(&mut pointers, &mut count);
            // SAFETY: Packing addresses the live locals above in the tested ABI order.
            let observed = unsafe { ingest::<3, 1>(&mut arguments) };

            assert_eq!(observed, expected);
        }
    }

    #[test]
    fn paired_ingests_two_device_pointers_then_count_and_width() {
        for seed in 1..=32_u32 {
            let mut pointers = [
                0xfedc_ba98_0000_0000 + u64::from(seed),
                0x1234_5678_9000_0000,
            ];
            let mut count = seed * 19;
            let mut width = seed * 7;
            let expected = (pointers, [count, width]);

            let mut arguments = paired(&mut pointers, &mut count, &mut width);
            // SAFETY: Packing addresses the live locals above in the tested ABI order.
            let observed = unsafe { ingest::<2, 2>(&mut arguments) };

            assert_eq!(observed, expected);
        }
    }

    #[test]
    fn gather_ingests_two_device_pointers_then_six_distinct_words() {
        for seed in 1..=32_u32 {
            let mut pointers = [
                0x1234_abcd_0000_0000 + u64::from(seed),
                0xfedc_ba98_0000_0000,
            ];
            let mut words = [
                seed * 31,
                seed * 23,
                seed * 43,
                seed * 3,
                seed * 11,
                seed * 5,
            ];
            let expected = (pointers, words);

            let mut arguments = gather(&mut pointers, &mut words);
            // SAFETY: Packing addresses the live locals above in the tested ABI order.
            let observed = unsafe { ingest::<2, 6>(&mut arguments) };

            assert_eq!(observed, expected);
        }
    }

    #[test]
    fn concat_ingests_three_device_pointers_then_count_and_width() {
        for seed in 1..=32_u32 {
            let mut pointers = [
                0x1234_5678_0000_0000 + u64::from(seed),
                0xabcd_ef01_0000_0000,
                u64::MAX,
            ];
            let mut words = [seed * 29, seed * 13];
            let expected = (pointers, words);

            let mut arguments = concat(&mut pointers, &mut words);
            // SAFETY: Packing addresses the live locals above in the tested ABI order.
            let observed = unsafe { ingest::<3, 2>(&mut arguments) };

            assert_eq!(observed, expected);
        }
    }

    #[test]
    fn sink_error_preserves_storage_for_a_fresh_pack() {
        let mut pointers = [u64::MAX, 0x1234_5678_abcd_ef01];
        let mut words = [1, 2, 3, 4, 5, 6];
        let expected = (pointers, words);

        let mut sink = || -> Result<(), &'static str> {
            let mut arguments = gather(&mut pointers, &mut words);
            // SAFETY: All eight slots address the live locals above.
            assert_eq!(unsafe { ingest::<2, 6>(&mut arguments) }, expected);
            Err("launch failed")
        };
        let result = sink();

        assert_eq!(result, Err("launch failed"));
        let mut arguments = gather(&mut pointers, &mut words);
        // SAFETY: Repacking borrows the same still-live storage after the error.
        assert_eq!(unsafe { ingest::<2, 6>(&mut arguments) }, expected);
    }

    #[test]
    fn sink_unwind_preserves_storage_for_a_fresh_pack() {
        let mut pointers = [u64::MAX, 0x1234_5678_abcd_ef01, 0x9876_5432_1234_5678];
        let mut words = [73, 19];
        let expected = (pointers, words);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut arguments = concat(&mut pointers, &mut words);
            // SAFETY: All five slots address the live locals outside this closure.
            assert_eq!(unsafe { ingest::<3, 2>(&mut arguments) }, expected);
            panic!("sink unwound");
        }));

        assert!(result.is_err());
        let mut arguments = concat(&mut pointers, &mut words);
        // SAFETY: Repacking borrows the still-live storage after unwinding.
        assert_eq!(unsafe { ingest::<3, 2>(&mut arguments) }, expected);
    }
}
