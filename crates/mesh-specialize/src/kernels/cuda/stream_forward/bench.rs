//! `MESH_SPECIALIZE_EXECUTION=legacy|stream|graph` selection for the model benchmark.

use super::{StreamForward, decode_graph::ensure_position_attention, graph_decode::GraphDecode};
use crate::kernels::{
    DecoderConfig,
    cuda::{
        driver::{Context, Module},
        resident_model::{Model, SelectedOutput, Session},
        resident_weights::ResidentWeights,
    },
};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Value, json};
use std::sync::OnceLock;
pub(super) mod prefix;
mod sampling;
pub(in crate::kernels::cuda) fn prefix_requested() -> Result<bool> {
    Ok(prefix::current()?.is_some())
}

pub(in crate::kernels::cuda) fn prefix_admission(
    mode: crate::kernels::stream_verify_check::speculation::mode::Mode,
    timing: crate::kernels::request_timing::BenchmarkTiming,
    profiling: bool,
) -> Result<()> {
    if prefix_requested()? {
        ensure!(
            matches!(
                mode,
                crate::kernels::stream_verify_check::speculation::mode::Mode::Off
            ) && !profiling
                && timing == crate::kernels::request_timing::BenchmarkTiming::RawIdsV2,
            "prefix cache requires ordinary raw-ID timing without phase profiling"
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels::cuda) enum Execution {
    Legacy,
    Stream,
    Graph,
}

impl Execution {
    pub(in crate::kernels::cuda) fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Stream => "stream",
            Self::Graph => "graph",
        }
    }

    /// Read once per process; absent means stream.
    pub(in crate::kernels::cuda) fn current() -> Result<Self> {
        static VALUE: OnceLock<Result<Execution, String>> = OnceLock::new();
        match VALUE.get_or_init(|| match std::env::var("MESH_SPECIALIZE_EXECUTION") {
            Ok(value) => parse(Some(&value)).map_err(|error| error.to_string()),
            Err(std::env::VarError::NotPresent) => parse(None).map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        }) {
            Ok(value) => Ok(*value),
            Err(error) => Err(anyhow!(error.clone())),
        }
    }
}

fn parse(value: Option<&str>) -> Result<Execution> {
    match value {
        Some("legacy") => Ok(Execution::Legacy),
        None | Some("stream") => Ok(Execution::Stream),
        Some("graph") => Ok(Execution::Graph),
        _ => bail!("MESH_SPECIALIZE_EXECUTION must be legacy, stream or graph"),
    }
}

/// Selected-token forward through either the legacy model or `StreamForward`.
pub(in crate::kernels::cuda) struct Runner<'a, 'm, 'w, 'ctx> {
    model: &'a Model<'w, 'ctx>,
    execution: Execution,
    stream: Option<StreamForward<'m, 'w, 'ctx>>,
    sampler: Option<std::cell::RefCell<sampling::Sampler>>,
    prefix: Option<std::cell::RefCell<prefix::CachedPrefill<'ctx>>>,
}

impl<'a, 'm, 'w, 'ctx> Runner<'a, 'm, 'w, 'ctx> {
    /// The benchmark-only lead uses the same stream as the upcoming prefill.
    pub(in crate::kernels::cuda) fn bench_clock_lead(
        &self,
        context: &Context,
        module: &Module<'_>,
        duration_us: u64,
    ) -> Result<()> {
        super::super::resident_model_bench::clock_lead::launch(
            context,
            module,
            self.stream.as_ref().map(|forward| &forward.stream),
            duration_us,
        )
    }

    pub(in crate::kernels::cuda) fn new(
        execution: Execution,
        model: &'a Model<'w, 'ctx>,
        weights: &'w ResidentWeights<'ctx>,
        module: &'m Module<'ctx>,
        config: &DecoderConfig,
        max_rows: usize,
    ) -> Result<Self> {
        let sampling = crate::kernels::sampling_request::current()?;
        ensure!(
            sampling.is_none() || execution == Execution::Stream,
            "host sampling requires stream execution"
        );
        if execution == Execution::Graph {
            ensure_position_attention(crate::kernels::attention_profile::current()?)?;
        }
        let stream = match execution {
            Execution::Legacy => None,
            Execution::Stream | Execution::Graph => {
                let max_rows = max_rows.min(super::max_rows::current()?);
                Some(StreamForward::new(weights, module, config, max_rows)?)
            }
        };
        Ok(Self {
            model,
            execution,
            stream,
            prefix: None,
            sampler: sampling
                .map(sampling::Sampler::new)
                .transpose()?
                .map(std::cell::RefCell::new),
        })
    }

    pub(in crate::kernels::cuda) fn forward_selected(
        &self,
        ctx: &Context,
        module: &Module<'_>,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<SelectedOutput> {
        ensure!(
            self.execution != Execution::Graph || session.cursor.past() == 0,
            "graph decode requires prepare_decode and replay; eager fallback is forbidden"
        );
        match &self.stream {
            None => self.model.forward_selected(ctx, module, tokens, session),
            Some(stream) => {
                let output = stream.forward_chunked(tokens, session)?;
                let token = match &self.sampler {
                    Some(sampler) => sampler
                        .borrow_mut()
                        .select(&stream.download_logits()?, Some(tokens))?,
                    None => output.token,
                };
                Ok(SelectedOutput {
                    token,
                    past: output.past,
                })
            }
        }
    }

    /// Eager or graph-replayed verify forward of `2..=5` rows; returns the
    /// per-row selections. Used by the stream profiler's `verify` phase.
    pub(in crate::kernels::cuda) fn forward_verify(
        &self,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<Vec<u32>> {
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| anyhow!("verify forward requires stream execution"))?;
        Ok(stream.forward_verify(tokens, session)?.tokens)
    }

    pub(in crate::kernels::cuda) fn forward_selected_decode(
        &self,
        ctx: &Context,
        module: &Module<'_>,
        tokens: &[u32],
        session: &mut Session<'_>,
    ) -> Result<SelectedOutput> {
        match &self.stream {
            None => self
                .model
                .forward_selected_decode(ctx, module, tokens, session),
            Some(stream) => {
                let output = stream.forward(tokens, session, self.sampler.is_some())?;
                let token = match &self.sampler {
                    Some(sampler) => sampler.borrow_mut().select(
                        output
                            .logits
                            .as_deref()
                            .ok_or_else(|| anyhow!("sampled logits missing"))?,
                        None,
                    )?,
                    None => output.token,
                };
                Ok(SelectedOutput {
                    token,
                    past: output.past,
                })
            }
        }
    }

    pub(in crate::kernels::cuda) fn configure_prefix(
        &mut self,
        artifact: &crate::artifact::model_source::ModelArtifact,
        ptx: &str,
        capacity: usize,
    ) -> Result<()> {
        if let Some(limits) = prefix::current()? {
            use sha2::{Digest, Sha256};
            ensure!(
                self.execution == Execution::Stream && self.sampler.is_none(),
                "cached prefill requires ordinary unsampled stream execution"
            );
            let mut arithmetic = Sha256::new();
            arithmetic.update(ptx.as_bytes());
            arithmetic.update(serde_json::to_vec(&self.report())?);
            let identity = crate::engine::prefix_cache::PrefixIdentity::new(
                hex::encode(Sha256::digest(serde_json::to_vec(artifact.identity())?)),
                hex::encode(arithmetic.finalize()),
                crate::kernels::kv_dtype::current()?.name(),
                format!("qwen-capacity-{capacity}"),
            )?;
            self.prefix = Some(std::cell::RefCell::new(prefix::CachedPrefill::new(
                identity, limits,
            )?));
        }
        Ok(())
    }

    pub(in crate::kernels::cuda) fn prefill_request(
        &self,
        ctx: &'ctx Context,
        module: &Module<'_>,
        config: &DecoderConfig,
        tokens: &[u32],
    ) -> Result<(Session<'ctx>, u32, f64)> {
        match &self.prefix {
            Some(cache) => {
                let start = std::time::Instant::now();
                let (session, token) = cache.borrow_mut().forward(
                    self.stream
                        .as_ref()
                        .ok_or_else(|| anyhow!("cached stream missing"))?,
                    config,
                    tokens,
                )?;
                Ok((session, token, start.elapsed().as_secs_f64()))
            }
            None => {
                let mut session = Session::new(ctx, config)?;
                let start = std::time::Instant::now();
                let output = self.forward_selected(ctx, module, tokens, &mut session)?;
                ctx.synchronize()?;
                Ok((session, output.token, start.elapsed().as_secs_f64()))
            }
        }
    }

    pub(in crate::kernels::cuda) fn retire_request_readers(&self) -> Result<()> {
        if let Some(stream) = &self.stream {
            ensure!(
                stream.retire_boundary_readers()? == 0,
                "request executable readers remained live"
            );
        }
        Ok(())
    }

    /// Bind once, after prefill and outside every decode timing interval.
    pub(in crate::kernels::cuda) fn prepare_decode<'s>(
        &'s mut self,
        session: &'s mut Session<'ctx>,
    ) -> Result<DecodeRunner<'s, 'a, 'm, 'w, 'ctx>> {
        if self.execution == Execution::Graph {
            let stream = self
                .stream
                .as_mut()
                .ok_or_else(|| anyhow!("graph stream missing"))?;
            Ok(DecodeRunner::Graph(Box::new(GraphDecode::capture(
                stream, session,
            )?)))
        } else {
            Ok(DecodeRunner::Eager {
                runner: self,
                session,
            })
        }
    }

    pub(in crate::kernels::cuda) fn report(&self) -> Value {
        match &self.stream {
            None => json!({"execution": Execution::Legacy.name()}),
            Some(stream) => json!({
                "execution": self.execution.name(),
                "stream_forward": stream.report(),
                "sampling":self.sampler.as_ref().map(|s|s.borrow().report()),
                "prefix_cache":self.prefix.as_ref().map(|s|s.borrow().report()),
            }),
        }
    }
}

/// Holds the session lease for the complete decode phase, never a foreign session.
pub(in crate::kernels::cuda) enum DecodeRunner<'s, 'a, 'm, 'w, 'ctx> {
    Eager {
        runner: &'s Runner<'a, 'm, 'w, 'ctx>,
        session: &'s mut Session<'ctx>,
    },
    Graph(Box<GraphDecode<'s, 'm, 'w, 'ctx>>),
}

impl DecodeRunner<'_, '_, '_, '_, '_> {
    pub(in crate::kernels::cuda) fn is_graph(&self) -> bool {
        matches!(self, Self::Graph(_))
    }

    pub(in crate::kernels::cuda) fn forward(
        &mut self,
        context: &Context,
        module: &Module<'_>,
        token: u32,
    ) -> Result<SelectedOutput> {
        match self {
            Self::Eager { runner, session } => {
                runner.forward_selected_decode(context, module, &[token], session)
            }
            Self::Graph(graph) => {
                let output = graph.replay(token, false)?;
                Ok(SelectedOutput {
                    token: output.token,
                    past: output.past,
                })
            }
        }
    }

    pub(in crate::kernels::cuda) fn report(&self) -> Option<Value> {
        match self {
            Self::Graph(graph) => Some(graph.report()),
            Self::Eager { .. } => None,
        }
    }

    pub(in crate::kernels::cuda) fn successful_graph_replays(&self) -> Option<usize> {
        match self {
            Self::Graph(graph) => Some(graph.successful_replays()),
            Self::Eager { .. } => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Execution, parse};

    #[test]
    fn execution_defaults_to_stream_and_rejects_unknown_values() {
        assert_eq!(parse(None).unwrap(), Execution::Stream);
        assert_eq!(parse(Some("legacy")).unwrap(), Execution::Legacy);
        assert_eq!(parse(Some("stream")).unwrap(), Execution::Stream);
        assert_eq!(parse(Some("graph")).unwrap(), Execution::Graph);
        assert!(parse(Some("unknown")).is_err());
    }
}
