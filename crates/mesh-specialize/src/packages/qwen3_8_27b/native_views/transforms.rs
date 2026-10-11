//! Bit-preserving layout operations with independently indexed inverse checks.
use super::Transform;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;

pub(super) fn forward(kind: &Transform, source: &[u8]) -> Result<Vec<u8>> {
    match kind {
        Transform::Copy => Ok(source.to_vec()),
        Transform::Rows { row_bytes, order } => {
            ensure!(
                *row_bytes > 0 && source.len().is_multiple_of(*row_bytes),
                "invalid row transform extent"
            );
            ensure!(
                order.iter().copied().collect::<BTreeSet<_>>().len() == order.len(),
                "duplicate row in native permutation"
            );
            let bytes = row_bytes
                .checked_mul(order.len())
                .context("row transform overflow")?;
            let mut out = Vec::with_capacity(bytes);
            for &row in order {
                let start = row
                    .checked_mul(*row_bytes)
                    .context("row address overflow")?;
                let end = start
                    .checked_add(*row_bytes)
                    .context("row extent overflow")?;
                out.extend_from_slice(
                    source
                        .get(start..end)
                        .context("row outside native parent")?,
                );
            }
            Ok(out)
        }
    }
}

pub(super) fn verify_inverse(kind: &Transform, source: &[u8], output: &[u8]) -> Result<()> {
    match kind {
        Transform::Copy => ensure!(source == output, "native copied bytes changed"),
        Transform::Rows { row_bytes, order } => {
            ensure!(
                order.len().checked_mul(*row_bytes) == Some(output.len()),
                "inverse row size mismatch"
            );
            for (i, &row) in order.iter().enumerate() {
                ensure!(
                    source.get(row * row_bytes..(row + 1) * row_bytes)
                        == Some(&output[i * row_bytes..(i + 1) * row_bytes]),
                    "inverse row permutation mismatch"
                );
            }
            // Unselected parent rows remain in the source artifact and in other views.
        }
    }
    Ok(())
}
