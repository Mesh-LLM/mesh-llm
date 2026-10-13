use super::super::{BF16_BYTES, INTERMEDIATE, Model};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    native_mtp_q8_projection::{self, DeviceProjectionRequest, ProjectionKind},
    resident_norm::residual_add,
};
use anyhow::{Context as _, Result, anyhow, ensure};
use std::sync::OnceLock;

pub(super) fn run<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    attention_output: &super::super::attention::BlockOutput<'_>,
    rows: usize,
) -> Result<Buffer<'a>> {
    let gate_up = native_mtp_q8_projection::project_resident_q8_device(DeviceProjectionRequest {
        context,
        module,
        resident: model.native,
        carrier_view: &model.native.views().mlp_gate,
        input: &attention_output.normalized,
        kind: ProjectionKind::MlpGateUp,
        tokens: rows,
    })?;
    let activation = if paired_activation()? {
        super::super::activation::silu_mul_paired(context, module, &gate_up, rows, INTERMEDIATE)?
    } else {
        let (gate, up) = split_gate_up(context, &gate_up, rows)?;
        super::super::activation::silu_mul(context, module, &gate, &up)?
    };
    let down = native_mtp_q8_projection::project_resident_q8_device(DeviceProjectionRequest {
        context,
        module,
        resident: model.native,
        carrier_view: &model.native.views().mlp_down,
        input: &activation,
        kind: ProjectionKind::MlpDown,
        tokens: rows,
    })?;
    let residual = residual_add(context, module, &attention_output.residual, &down)?;
    model.final_norm.run(context, module, &residual, rows)
}

const PAIRED_ENV: &str = "MESH_SPECIALIZE_MTP_PAIRED_SILU";

/// `on` (default) reads the fused gate/up rows directly; `off` restores the
/// per-row split copies. Both run the same per-element arithmetic. Process-fixed:
/// the environment is read and parsed once, not on every forward.
fn paired_activation() -> Result<bool> {
    static VALUE: OnceLock<Result<bool, String>> = OnceLock::new();
    cached_paired(&VALUE, || std::env::var(PAIRED_ENV).ok())
}

/// The parse of the first `read`, kept in `cell` (errors included) for every later call.
fn cached_paired(
    cell: &OnceLock<Result<bool, String>>,
    read: impl FnOnce() -> Option<String>,
) -> Result<bool> {
    let parsed =
        cell.get_or_init(|| parse_paired(read().as_deref()).map_err(|error| error.to_string()));
    parsed.clone().map_err(|error| anyhow!(error))
}

fn parse_paired(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => anyhow::bail!("{PAIRED_ENV} must be on or off, found {other}"),
    }
}

fn split_gate_up<'a>(
    context: &'a Context,
    combined: &Buffer<'_>,
    rows: usize,
) -> Result<(Buffer<'a>, Buffer<'a>)> {
    let row_bytes = INTERMEDIATE
        .checked_mul(2)
        .context("native MLP projection row extent overflow")?;
    let expected = rows
        .checked_mul(row_bytes)
        .and_then(|elements| elements.checked_mul(BF16_BYTES))
        .context("native MLP projection extent overflow")?;
    ensure!(
        combined.belongs_to(context) && combined.len() == expected,
        "native MLP projection output extent mismatch"
    );
    let branch_bytes = rows
        .checked_mul(INTERMEDIATE)
        .and_then(|elements| elements.checked_mul(BF16_BYTES))
        .context("native MLP branch extent overflow")?;
    let gate = Buffer::new(context, branch_bytes)?;
    let up = Buffer::new(context, branch_bytes)?;
    for row in 0..rows {
        let source = row
            .checked_mul(row_bytes * BF16_BYTES)
            .context("native MLP source offset overflow")?;
        let destination = row
            .checked_mul(INTERMEDIATE * BF16_BYTES)
            .context("native MLP destination offset overflow")?;
        gate.copy_from_at(destination, combined, source, INTERMEDIATE * BF16_BYTES)?;
        up.copy_from_at(
            destination,
            combined,
            source + INTERMEDIATE * BF16_BYTES,
            INTERMEDIATE * BF16_BYTES,
        )?;
    }
    Ok((gate, up))
}

#[cfg(test)]
mod tests {
    use super::{cached_paired, parse_paired};
    use std::sync::OnceLock;

    #[test]
    fn paired_activation_reads_the_environment_once() {
        let cell = OnceLock::new();
        let mut reads = 0;

        let first = cached_paired(&cell, || {
            reads += 1;
            Some("off".into())
        });
        let second = cached_paired(&cell, || {
            reads += 1;
            Some("on".into())
        });

        assert!(!first.unwrap());
        assert!(!second.unwrap());
        assert_eq!(reads, 1);
    }

    #[test]
    fn paired_activation_keeps_the_first_parse_error() {
        let cell = OnceLock::new();

        let first = cached_paired(&cell, || Some("yes".into()));
        let second = cached_paired(&cell, || None);

        let message = first.unwrap_err().to_string();
        assert!(
            message.contains("must be on or off, found yes"),
            "{message}"
        );
        assert_eq!(second.unwrap_err().to_string(), message);
    }

    #[test]
    fn paired_activation_defaults_on_and_rejects_other_values() {
        assert!(parse_paired(None).unwrap());
        assert!(parse_paired(Some("on")).unwrap());
        assert!(!parse_paired(Some("off")).unwrap());
        assert!(parse_paired(Some("yes")).is_err());
    }
}
