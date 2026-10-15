use super::super::ChainSlot;
use crate::kernels::cuda::resident_embedding::Embedding;
use std::cell::Cell;

pub(super) trait InputRoute {
    fn set(&self, pointer: Option<u64>);
}

impl InputRoute for Embedding<'_, '_> {
    fn set(&self, pointer: Option<u64>) {
        self.set_device_ids(pointer);
    }
}

pub(super) struct RouteReset<'a, Input: InputRoute> {
    output: &'a Cell<Option<ChainSlot>>,
    input: &'a Input,
}

impl<'a, Input: InputRoute> RouteReset<'a, Input> {
    pub(super) fn install(
        output: &'a Cell<Option<ChainSlot>>,
        input: &'a Input,
        lanes: (ChainSlot, Option<u64>),
    ) -> Self {
        output.set(Some(lanes.0));
        input.set(lanes.1);
        Self { output, input }
    }
}

impl<Input: InputRoute> Drop for RouteReset<'_, Input> {
    fn drop(&mut self) {
        self.output.set(None);
        self.input.set(None);
    }
}

#[cfg(test)]
mod tests {
    use super::{ChainSlot, InputRoute, RouteReset};
    use std::cell::Cell;

    impl InputRoute for Cell<Option<u64>> {
        fn set(&self, pointer: Option<u64>) {
            Self::set(self, pointer);
        }
    }

    #[test]
    fn both_routes_clear_on_success_error_and_unwind() {
        for completion in [0, 1, 2] {
            let slot = ChainSlot {
                record: 32,
                id: 48,
                flag: 52,
            };
            let output = Cell::new(None);
            let input = Cell::new(None);

            let _result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _reset = RouteReset::install(&output, &input, (slot, Some(16)));
                match completion {
                    0 => Ok(()),
                    1 => Err("forward failed"),
                    _ => panic!("forward panicked"),
                }
            }));

            assert_eq!(output.get(), None);
            assert_eq!(input.get(), None);
        }
    }

    #[test]
    fn suffix_start_uses_host_input_while_recursion_routes_previous_id() {
        let slot = ChainSlot {
            record: 32,
            id: 48,
            flag: 52,
        };
        for pointer in [None, Some(16)] {
            let output = Cell::new(None);
            let input = Cell::new(None);

            let _reset = RouteReset::install(&output, &input, (slot, pointer));

            assert_eq!(output.get(), Some(slot));
            assert_eq!(input.get(), pointer);
        }
    }
}
