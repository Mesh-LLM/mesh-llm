//! Receipt identity bound to the observed process and launch position.
use super::super::model::*;
use super::{Attempt, DynResult, Job, collect, require};
use std::fs;

pub(super) fn verify_receipts(
    job: &Job,
    observed: u8,
    manifest: &Manifest,
    attempt: &Attempt,
) -> DynResult<()> {
    require(
        fs::symlink_metadata(&job.receipt_directory)?
            .file_type()
            .is_dir(),
        "producer receipt directory is not a real directory",
    )?;
    let cell = manifest
        .cells
        .iter()
        .find(|c| c.key == job.cell)
        .ok_or("unknown job cell")?;
    let pid = attempt.process_id.ok_or("producer never started")?;
    let side = match job.side {
        Side::Ours => "ours",
        Side::Ninfer => "ninfer",
    };
    for (name, role) in [
        ("warmup.json", Role::Warmup),
        ("measured.json", Role::Measured),
    ] {
        let path = job.receipt_directory.join(name);
        require(
            fs::symlink_metadata(&path)?.file_type().is_file(),
            "receipt must be a regular file",
        )?;
        let receipt: RequestReceipt = serde_json::from_slice(&fs::read(path)?)?;
        require(
            receipt.role == role
                && receipt.side == job.side
                && receipt.cell == job.cell
                && receipt.pair == job.pair
                && receipt.pair_position == observed
                && receipt.process_id == format!("{side}-{pid}"),
            "receipt differs from observed launch identity/position",
        )?;
        require(
            receipt.exit_code == attempt.exit_code,
            "receipt exit differs from subprocess exit",
        )?;
        collect::validate_receipt(&receipt, cell, manifest)?;
        require(receipt.completed, "producer receipt is incomplete")?;
    }
    Ok(())
}
