use super::{
    same_fixture::boundary,
    same_scratch::{Owned, Scratch, read},
};
use anyhow::Result;
use std::ops::Range;

pub(super) struct Writes<'a, 'ctx> {
    pub(super) ranges: Vec<(&'a Owned<'ctx>, Range<usize>, usize)>,
}

pub(super) struct Retention {
    expected: Vec<Vec<u8>>,
}

impl Retention {
    pub(super) fn new(scratch: &Scratch<'_>) -> Self {
        Self {
            expected: scratch
                .owners()
                .iter()
                .map(|owner| owner.expected.clone())
                .collect(),
        }
    }

    pub(super) fn check(&mut self, scratch: &Scratch<'_>, writes: Writes<'_, '_>) -> Result<()> {
        let mut observed = Vec::new();
        for (owner, expected) in scratch.owners().iter().zip(&self.expected) {
            let bytes = read(owner, owner.len())?;
            let write = writes
                .ranges
                .iter()
                .find(|(destination, _, _)| destination.pointer() == owner.pointer())
                .map(|(_, range, width)| (range.clone(), *width));
            boundary::transition(expected, &bytes, write)?;
            observed.push(bytes);
        }
        self.expected = observed;
        Ok(())
    }
}
