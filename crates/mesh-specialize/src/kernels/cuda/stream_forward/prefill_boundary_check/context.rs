//! Actual sparse physical mapping, stable addressing, and independent retirement.
use crate::kernels::cuda::driver::{Context, vmm::Vmm};
use anyhow::{Result, ensure};

pub(super) fn run(context: &Context) -> Result<serde_json::Value> {
    let bytes = 64 * 1024 * 1024 + 17;
    let mut arena = Vmm::new(context, bytes)?;
    let pointer = arena.pointer();
    ensure!(
        arena.len() == bytes && arena.mapped_bytes() == 0,
        "virtual reservation allocated physical backing"
    );
    ensure!(arena.check_mapped(0..1).is_err(), "unmapped range admitted");
    let first = vec![0x37; 4099];
    arena.ensure_range(127, first.len())?;
    arena.upload_at(127, &first)?;
    let initial = arena.mapped_bytes();
    arena.ensure_range(127, first.len())?;
    ensure!(
        arena.mapped_bytes() == initial,
        "repeated mapping allocated duplicate backing"
    );
    let tail = vec![0xa9; 4099];
    let offset = bytes - tail.len();
    arena.ensure_range(offset, tail.len())?;
    arena.upload_at(offset, &tail)?;
    ensure!(
        arena.pointer() == pointer,
        "virtual address moved while growing backing"
    );
    ensure!(
        arena
            .check_mapped(32 * 1024 * 1024..32 * 1024 * 1024 + 1)
            .is_err(),
        "unrequested middle page mapped"
    );
    let mut output = vec![0; first.len()];
    arena.download_at(127, &mut output)?;
    ensure!(
        output == first,
        "first sparse mapping changed after tail growth"
    );
    arena.download_at(offset, &mut output)?;
    ensure!(output == tail, "mapped logical tail roundtrip failed");
    let mapped = arena.mapped_bytes();
    ensure!(mapped < bytes / 4, "sparse backing did not remain bounded");
    drop(arena);
    Ok(
        serde_json::json!({"all_passed":true,"logical_bytes":bytes,"first_mapped_bytes":initial,
        "mapped_bytes":mapped,"stable_address":true,"middle_unmapped":true,"tail_roundtrip":true,
        "retired":true,"scope":"real driver VMM sparse pages; model session integration separate"}),
    )
}
