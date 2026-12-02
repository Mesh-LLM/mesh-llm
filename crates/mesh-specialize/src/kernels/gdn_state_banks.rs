//! Physical layout and admission for the alternate GDN recurrent bank.

use crate::engine::layout::Layout;
use anyhow::{Result, ensure};
use std::ops::Range;

pub(super) fn require_canonical_bank(alternate_is_current: bool) -> Result<()> {
    ensure!(
        !alternate_is_current,
        "raw state access requires the canonical GDN bank; rerun with MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE=off"
    );
    Ok(())
}

pub(super) fn recurrent(name: &str) -> bool {
    name.ends_with(".gdn.recurrent")
}

pub(super) fn require_canonical_range(
    alternate_is_current: bool,
    layout: &Layout,
    range: Range<u64>,
) -> Result<()> {
    if !alternate_is_current || range.is_empty() {
        return Ok(());
    }
    // Canonical layouts have disjoint regions in offset order.
    let first = layout
        .regions
        .partition_point(|r| r.offset + r.length <= range.start);
    require_canonical_bank(
        layout.regions[first..]
            .iter()
            .take_while(|r| r.offset < range.end)
            .any(|r| recurrent(&r.name)),
    )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_access_refuses_only_the_alternate_current_bank() {
        assert!(require_canonical_bank(false).is_ok());
        assert!(
            require_canonical_bank(true)
                .unwrap_err()
                .to_string()
                .contains("MESH_SPECIALIZE_GDN_VERIFY_SPLIT_STATE=off")
        );
    }

    #[test]
    fn raw_range_refuses_only_overlap_with_alternate_recurrence() {
        let layout = Layout::new(
            [
                "layers.00.gdn.history",
                "layers.00.gdn.recurrent",
                "layers.01.attention.k_status",
                "layers.02.gdn.recurrent",
                "layers.03.attention.v_status",
            ]
            .map(|name| (name.to_owned(), 256)),
        )
        .unwrap();

        for (range, overlaps) in [
            (0..256, false),
            (1024..1280, false),
            (512..768, false),
            (256..512, true),
            (255..257, true),
            (511..513, true),
            (800..801, true),
            (384..384, false),
        ] {
            for alternate in [false, true] {
                assert_eq!(
                    require_canonical_range(alternate, &layout, range.clone()).is_err(),
                    alternate && overlaps,
                    "alternate={alternate}, range={range:?}",
                );
            }
        }
    }
}
