//! Physical layout for the alternate GDN recurrent bank.

use crate::engine::layout::Layout;
use anyhow::Result;

pub(super) fn recurrent(name: &str) -> bool {
    name.ends_with(".gdn.recurrent")
}

pub(super) fn bank_layout(layout: &Layout) -> Result<Layout> {
    Layout::new(
        layout
            .regions
            .iter()
            .filter(|r| recurrent(&r.name))
            .map(|r| (r.name.clone(), r.length)),
    )
}
