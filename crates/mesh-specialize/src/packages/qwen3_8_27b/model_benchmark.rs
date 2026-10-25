//! Bounded fixed-length raw-token performance experiment for the resident decoder.
use crate::{
    artifact::model_source::ModelArtifact,
    kernels::{ModelBenchRequest, stream_verify_check::speculation},
};
use anyhow::{Context, Result, ensure};
use std::path::Path;

mod identity;

pub fn run(
    path: &Path,
    ptx: &str,
    device: i32,
    request: &ModelBenchRequest<'_>,
) -> Result<serde_json::Value> {
    let mode = speculation::mode::current()?;
    let capacity = resolve_capacity(request, mode)?;
    let mut artifact = ModelArtifact::open(path)?;
    super::inventory::validate(artifact.directory())?;
    let objects = super::schedule::text_objects(artifact.directory())?;
    let config = super::decoder::config(capacity)?;
    let mut report =
        crate::kernels::model_benchmark(ptx, device, &mut artifact, &objects, &config, request)?;
    if let ModelArtifact::Ninfer(source) = &mut artifact {
        report["raw_token_identity"] = identity::report(source, mode)?;
    }
    report["identity"] = serde_json::json!(artifact.identity());
    report["model_source"] = artifact.verification_report();
    Ok(report)
}

fn resolve_capacity(
    request: &ModelBenchRequest<'_>,
    mode: speculation::mode::Mode,
) -> Result<usize> {
    ensure!(
        (1..=32_767).contains(&request.tokens.len())
            && (2..=512).contains(&request.output_tokens)
            && (1..=3).contains(&request.repetitions),
        "benchmark request exceeds bounds"
    );
    let required = match mode {
        speculation::mode::Mode::Off => request
            .tokens
            .len()
            .checked_add(request.output_tokens - 1)
            .context("benchmark capacity overflow")?,
        speculation::mode::Mode::Mtp(_) => speculation::required_capacity(
            request.tokens.len(),
            speculation::OutputTokens::try_from(request.output_tokens)?,
        )?,
    };
    let capacity = request.capacity.unwrap_or(required);
    ensure!(
        (1..=40_960).contains(&capacity),
        "benchmark capacity must be in 1..=40960"
    );
    ensure!(
        capacity >= required,
        "benchmark capacity {capacity} is below required capacity {required}"
    );
    Ok(capacity)
}

/// Real-weight isolated workspace experiment, separate from model throughput.
pub fn mlp_workspace(path: &Path, ptx: &str, device: i32) -> Result<serde_json::Value> {
    let mut artifact = ModelArtifact::open(path)?;
    super::inventory::validate(artifact.directory())?;
    let cases = [(0, false), (56, true)].map(|(layer, fp8)| crate::kernels::MlpWorkspaceCase {
        prefix: format!("tensors/model.language_model.layers.{layer}.mlp"),
        width: 5120,
        channels: 17408,
        fp8,
    });
    let objects = super::schedule::text_objects(artifact.directory())?
        .into_iter()
        .filter(|o| {
            cases
                .iter()
                .any(|c| o.name.starts_with(&format!("{}.", c.prefix)))
        })
        .collect::<Vec<_>>();
    let mut report =
        crate::kernels::mlp_workspace_trial(ptx, device, &mut artifact, &objects, &cases)?;
    report["identity"] = serde_json::json!(artifact.identity());
    report["model_source"] = artifact.verification_report();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::stream_verify_check::{VerifyDepth, speculation::mode::Mode};

    const TOKENS: &[u32] = [1_u32; 512].as_slice();
    const MODES: [(Mode, usize); 3] = [
        (Mode::Off, 767),
        (Mode::Mtp(VerifyDepth::One), 768),
        (Mode::Mtp(VerifyDepth::Four), 768),
    ];

    #[test]
    fn capacity_is_mode_required_when_omitted() {
        let request = ModelBenchRequest {
            tokens: TOKENS,
            output_tokens: 256,
            repetitions: 1,
            capacity: None,
        };
        for (mode, expected) in MODES {
            let capacity = resolve_capacity(&request, mode).unwrap();
            assert_eq!(capacity, expected);
        }
    }

    #[test]
    fn capacity_preserves_explicit_maximum_when_requested() {
        let request = ModelBenchRequest {
            tokens: TOKENS,
            output_tokens: 256,
            repetitions: 1,
            capacity: Some(40_960),
        };
        for (mode, _) in MODES {
            let capacity = resolve_capacity(&request, mode).unwrap();
            assert_eq!(capacity, 40_960);
        }
    }

    #[test]
    fn capacity_accepts_exact_requirement_when_explicit() {
        for (mode, required) in MODES {
            let request = ModelBenchRequest {
                tokens: TOKENS,
                output_tokens: 256,
                repetitions: 1,
                capacity: Some(required),
            };
            let capacity = resolve_capacity(&request, mode).unwrap();
            assert_eq!(capacity, required);
        }
    }

    #[test]
    fn capacity_rejects_when_below_mode_requirement() {
        for (mode, required) in MODES {
            let request = ModelBenchRequest {
                tokens: TOKENS,
                output_tokens: 256,
                repetitions: 1,
                capacity: Some(required - 1),
            };
            let result = resolve_capacity(&request, mode);
            assert!(result.is_err());
        }
    }

    #[test]
    fn capacity_rejects_when_outside_native_bounds() {
        for (mode, _) in MODES {
            for capacity in [0, 40_961, usize::MAX] {
                let request = ModelBenchRequest {
                    tokens: &[1_u32],
                    output_tokens: 2,
                    repetitions: 1,
                    capacity: Some(capacity),
                };
                let result = resolve_capacity(&request, mode);
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn capacity_covers_maximal_prompt_and_output_when_omitted() {
        let tokens = vec![1_u32; 32_767];
        let request = ModelBenchRequest {
            tokens: &tokens,
            output_tokens: 512,
            repetitions: 3,
            capacity: None,
        };
        for (mode, expected) in [
            (Mode::Off, 33_278),
            (Mode::Mtp(VerifyDepth::One), 33_279),
            (Mode::Mtp(VerifyDepth::Four), 33_279),
        ] {
            let capacity = resolve_capacity(&request, mode).unwrap();
            assert_eq!(capacity, expected);
        }
    }

    #[test]
    fn capacity_rejects_request_bounds_even_when_explicit_capacity_fits() {
        for (prompt, output_tokens, repetitions) in [
            (0, 2, 1),
            (32_768, 2, 1),
            (1, 0, 1),
            (1, 1, 1),
            (1, 513, 1),
            (1, 2, 0),
            (1, 2, 4),
        ] {
            let tokens = vec![1_u32; prompt];
            let request = ModelBenchRequest {
                tokens: &tokens,
                output_tokens,
                repetitions,
                capacity: Some(40_960),
            };
            for (mode, _) in MODES {
                let result = resolve_capacity(&request, mode);
                assert!(result.is_err());
            }
        }
    }
}
