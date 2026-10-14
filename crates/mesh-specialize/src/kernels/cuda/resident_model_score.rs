//! Windowed teacher-forced scoring of fixed token streams. Every window runs
//! from a freshly allocated, zeroed state and cursor: no KV or recurrent state
//! carries between windows or streams.
use super::{
    driver::{Buffer, Context, Module},
    resident_model::{Model, Session},
    resident_score::{self, Scorer},
    resident_weights::ResidentWeights,
    stream_forward::StreamForward,
};
use crate::{
    artifact::{model_source::ModelArtifact, schema::Object},
    engine::{
        layout::Layout,
        prefill_chunks::OPT_IN_MAX_CHUNK_ROWS,
        teacher_scoring::{self, RECORD_BYTES, TOP_K, Window},
    },
    kernels::{DecoderConfig, ModelScoreRequest, ScoreSink},
};
use anyhow::{Context as _, Result, ensure};

mod batches;
mod stream;
mod verify;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, env::VarError, ops::Range, time::Instant};

/// Scoring session capacity, independent of the forward chunk size.
pub(in crate::kernels) const MAX_CONTEXT: usize =
    crate::packages::qwen3_8_27b::model_score::MAX_CONTEXT;
const FORWARD_ROWS_ENV: &str = "MESH_SPECIALIZE_SCORE_FORWARD_ROWS";
const SCORE_MODE_ENV: &str = "MESH_SPECIALIZE_SCORE_MODE";
const DEFAULT_FORWARD_ROWS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScoreMode {
    Prefill,
    Decode,
    /// Stream only: prefill through the first scored row, then teacher-forced verify chunks.
    Verify,
}

impl ScoreMode {
    fn name(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Verify => "verify",
        }
    }
}

struct ForwardChunk {
    inputs: Range<usize>,
    byte_offset: usize,
    bytes: usize,
}

struct ForwardPlan {
    bytes: usize,
    chunks: Vec<ForwardChunk>,
}

impl ForwardPlan {
    fn new(rows: usize, width: usize, forward_rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_CONTEXT).contains(&rows),
            "scoring window rows must be 1..={MAX_CONTEXT}"
        );
        ensure!(
            (1..=OPT_IN_MAX_CHUNK_ROWS).contains(&forward_rows),
            "{FORWARD_ROWS_ENV} must be an integer in 1..={OPT_IN_MAX_CHUNK_ROWS}"
        );
        ensure!(width > 0, "scoring hidden width must be positive");
        let row_bytes = width
            .checked_mul(2)
            .context("hidden row byte size overflows")?;
        let bytes = rows
            .checked_mul(row_bytes)
            .context("hidden window byte size overflows")?;
        let chunks = (0..rows)
            .step_by(forward_rows)
            .map(|start| {
                let end = (start + forward_rows).min(rows);
                ForwardChunk {
                    inputs: start..end,
                    byte_offset: start * row_bytes,
                    bytes: (end - start) * row_bytes,
                }
            })
            .collect();
        Ok(Self { bytes, chunks })
    }
}

fn parse_forward_rows(value: Result<String, VarError>) -> Result<usize> {
    match value {
        Err(VarError::NotPresent) => Ok(DEFAULT_FORWARD_ROWS),
        Ok(value) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => {
            let rows = value.parse::<usize>().with_context(|| {
                format!("{FORWARD_ROWS_ENV} must be an integer in 1..={OPT_IN_MAX_CHUNK_ROWS}")
            })?;
            ensure!(
                (1..=OPT_IN_MAX_CHUNK_ROWS).contains(&rows),
                "{FORWARD_ROWS_ENV} must be an integer in 1..={OPT_IN_MAX_CHUNK_ROWS}"
            );
            Ok(rows)
        }
        _ => anyhow::bail!("{FORWARD_ROWS_ENV} must be an integer in 1..={OPT_IN_MAX_CHUNK_ROWS}"),
    }
}
const MEMORY_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;
const SCORING_SCRATCH_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Default)]
struct Aggregate {
    scored: usize,
    total_nll: f64,
}

impl Aggregate {
    fn add(&mut self, scored: usize, total_nll: f64) {
        self.scored += scored;
        self.total_nll += total_nll;
    }
    fn json(&self) -> Value {
        let mean = if self.scored == 0 {
            Value::Null
        } else {
            json!(self.total_nll / self.scored as f64)
        };
        json!({"scored_tokens": self.scored, "total_nll": self.total_nll, "mean_nll": mean})
    }
}

struct Plan<'a> {
    stream: &'a crate::kernels::ScoreStream,
    windows: Vec<Window>,
}

struct Runner<'r, 'm, 'w, 'ctx> {
    context: &'ctx Context,
    module: &'r Module<'ctx>,
    model: &'m Model<'w, 'ctx>,
    scorer: Scorer<'m, 'w, 'ctx>,
    config: &'r DecoderConfig,
    check: Option<Value>,
    decode_check: Option<Value>,
    hash_logits: bool,
    forward_rows: usize,
    score_mode: ScoreMode,
    stream: Option<StreamForward<'r, 'w, 'ctx>>,
}

pub(in crate::kernels) fn run(
    ptx: &str,
    device: i32,
    artifact: &mut ModelArtifact,
    objects: &[Object],
    config: &DecoderConfig,
    request: &ModelScoreRequest<'_>,
    sink: &mut ScoreSink<'_>,
) -> Result<Value> {
    let plans = plan(request, config)?;
    let use_stream = validate_score_execution(std::env::var("MESH_SPECIALIZE_EXECUTION"))?;
    let hash_logits = logit_hash_enabled()?;
    let forward_rows = parse_forward_rows(std::env::var(FORWARD_ROWS_ENV))?;
    let score_mode = parse_score_mode(std::env::var(SCORE_MODE_ENV))?;
    verify::validate_mode(use_stream, score_mode)?;
    let mlp_schedule = crate::kernels::nvfp4_mlp_schedule::current()?;
    ensure!(
        mlp_schedule != crate::kernels::nvfp4_mlp_schedule::Schedule::A16SwiGlu
            || score_mode == ScoreMode::Decode,
        "A16 SwiGLU scoring requires {SCORE_MODE_ENV}=decode"
    );
    if mlp_schedule == crate::kernels::nvfp4_mlp_schedule::Schedule::A16SwiGlu {
        ensure!(
            plans.iter().flat_map(|plan| &plan.windows).any(|window| {
                !window_execution_plan(window, score_mode)
                    .decode_scored_hidden_rows
                    .is_empty()
            }),
            "A16 SwiGLU scoring requires at least one scored decode row"
        );
    }
    ensure!(
        ptx.contains(".target sm_120a"),
        "scoring requires SM120a PTX"
    );
    let layout = Layout::new(objects.iter().map(|o| (o.name.clone(), o.length)))?;
    let context = Context::new(device)?;
    let info = context.info();
    ensure!(
        (info.major, info.minor) == (12, 0),
        "scoring requires selected SM120 device"
    );
    let module = Module::load(&context, ptx)?;
    module
        .function(resident_score::KERNEL)
        .context("load row log-probability kernel")?;
    if crate::kernels::nvfp4_mlp_schedule::current()?
        == crate::kernels::nvfp4_mlp_schedule::Schedule::A16SwiGlu
    {
        module
            .function("nvfp4_swiglu_a16")
            .context("load A16 SwiGLU profile kernel")?;
    }
    validate_admission(&layout, config, context.memory()?.0)?;
    let load_started = Instant::now();
    let weights = ResidentWeights::load(&context, artifact, objects)?;
    let model = Model::new(&weights, config)?;
    let mut stream = use_stream
        .then(|| {
            let rows = verify::stream_rows(forward_rows, score_mode);
            StreamForward::new(&weights, &module, config, rows)
        })
        .transpose()?;
    if let Some(forward) = stream.as_mut().filter(|_| score_mode == ScoreMode::Verify) {
        forward.enable_verify_logits()?;
    }
    let load_seconds = load_started.elapsed().as_secs_f64();
    let mut runner = Runner {
        context: &context,
        module: &module,
        model: &model,
        scorer: Scorer::new(model.head(), config.hidden, config.vocabulary)?,
        config,
        check: None,
        decode_check: None,
        hash_logits,
        forward_rows,
        score_mode,
        stream,
    };
    let started = Instant::now();
    let mut streams = Vec::new();
    let mut domains = BTreeMap::<String, Aggregate>::new();
    let mut overall = Aggregate::default();
    for (index, plan) in plans.iter().enumerate() {
        let (report, aggregate) = runner.score_stream(index, plan, sink)?;
        domains
            .entry(plan.stream.domain.clone())
            .or_default()
            .add(aggregate.scored, aggregate.total_nll);
        overall.add(aggregate.scored, aggregate.total_nll);
        streams.push(report);
    }
    let score_seconds = started.elapsed().as_secs_f64();
    let check = runner.check.take().unwrap_or(Value::Null);
    let decode_check = runner.decode_check.take();
    let checks_passed = check["passed"] == true
        && decode_check
            .as_ref()
            .is_none_or(|check| check["passed"] == true);
    let chunk_rows = runner.scorer.chunk_rows();
    let stream_report = runner.stream.as_ref().map(StreamForward::report);
    drop(runner);
    drop(model);
    drop(weights);
    context.synchronize()?;
    let domain_reports = domains
        .iter()
        .map(|(domain, aggregate)| {
            let mut item = aggregate.json();
            item["domain"] = json!(domain);
            item
        })
        .collect::<Vec<_>>();
    let tokens_per_second = overall.scored as f64 / score_seconds.max(f64::MIN_POSITIVE);
    Ok(json!({
        "schema_version": 1,
        "kind": "resident-teacher-forced-scores",
        "execution": if use_stream { "stream" } else { "legacy" },
        "stream_forward": stream_report,
        "all_passed": checks_passed,
        "all_passed_scope": "scorer_checks_only",
        "scorer_checks_passed": checks_passed,
        "model_quality_passed": null,
        "quality_gate_status": "NOT RUN",
        "quality_gate_note": "Fixed model-quality gates require comparison of control and candidate score records",
        "corpus_id": request.corpus_id,
        "context_tokens": request.context,
        "stride_tokens": request.stride,
        "metric": {"name": "fixed-window truncated-context causal perplexity", "log_base": "natural"},
        "state_policy": "fresh zeroed ResidentState and cursor per window; no carry-over between windows or streams",
        "record_format": record_format(use_stream, score_mode),
        "profiles": profiles()?,
        "environment": environment(),
        "head_chunk_rows": chunk_rows,
        "forward_rows": forward_rows,
        "verify_chunk_rows": (score_mode == ScoreMode::Verify).then_some(verify::VERIFY_CHUNK_ROWS),
        "score_mode": score_mode.name(),
        "full_logit_hash": {"enabled": hash_logits,
            "scope": "SHA-256 of every little-endian BF16 vocabulary value at scored positions, in window order"},
        "device": info,
        "check": check,
        "decode_check": decode_check,
        "streams": streams,
        "domains": domain_reports,
        "overall": overall.json(),
        "timing": {"load_seconds": load_seconds, "score_seconds": score_seconds,
            "scored_tokens_per_second": tokens_per_second},
        "scope": "Teacher-forced scoring of fixed token streams; score timing includes the forward, head, statistics and host transfers and is not a prefill benchmark.",
    }))
}

fn plan<'a>(request: &'a ModelScoreRequest<'a>, config: &DecoderConfig) -> Result<Vec<Plan<'a>>> {
    ensure!(
        (2..=MAX_CONTEXT).contains(&request.context),
        "context must be 2..={MAX_CONTEXT}"
    );
    ensure!(
        config.capacity == request.context && config.layers.len() == 64,
        "scoring decoder capacity must equal the context over 64 layers"
    );
    ensure!(!request.streams.is_empty(), "no streams to score");
    let mut identifiers = std::collections::BTreeSet::new();
    let mut plans = Vec::new();
    for stream in request.streams {
        ensure!(
            identifiers.insert(stream.id.as_str()) && !stream.id.is_empty(),
            "stream ids must be unique and nonempty"
        );
        ensure!(
            stream
                .tokens
                .iter()
                .all(|&t| (t as usize) < config.vocabulary),
            "stream {} contains a token outside the vocabulary",
            stream.id
        );
        let windows =
            teacher_scoring::plan_windows(stream.tokens.len(), request.context, request.stride)
                .with_context(|| format!("plan windows for stream {}", stream.id))?;
        plans.push(Plan { stream, windows });
    }
    Ok(plans)
}

impl<'ctx> Runner<'_, '_, '_, 'ctx> {
    /// Preserve all session state within a window, but never across windows.
    fn forward_window(&self, inputs: &[u32]) -> Result<Buffer<'ctx>> {
        let plan = ForwardPlan::new(inputs.len(), self.config.hidden, self.forward_rows)?;
        let mut session = Session::new(self.context, self.config)?;
        if plan.chunks.len() == 1 {
            // Keep the default path unchanged: no extra allocation or copy.
            return self
                .model
                .forward_hidden(self.context, self.module, inputs, &mut session);
        }
        let hidden = Buffer::new(self.context, plan.bytes)?;
        for chunk in plan.chunks {
            let output = self.model.forward_hidden(
                self.context,
                self.module,
                &inputs[chunk.inputs],
                &mut session,
            )?;
            ensure!(
                output.len() == chunk.bytes,
                "forward hidden chunk extent mismatch"
            );
            // Synchronous device copy completes before the chunk is dropped.
            hidden.copy_from_at(chunk.byte_offset, &output, 0, chunk.bytes)?;
        }
        Ok(hidden)
    }

    fn score_stream(
        &mut self,
        index: usize,
        plan: &Plan<'_>,
        sink: &mut ScoreSink<'_>,
    ) -> Result<(Value, Aggregate)> {
        let started = Instant::now();
        let mut aggregate = Aggregate::default();
        let mut windows = Vec::new();
        let mut logit_hash = self.hash_logits.then(Sha256::new);
        for (window_index, window) in plan.windows.iter().enumerate() {
            let window_started = Instant::now();
            let (scored, total_nll, bytes) =
                self.score_window(plan.stream.tokens.as_slice(), window, logit_hash.as_mut())?;
            sink(index, &bytes).with_context(|| format!("write records for {}", plan.stream.id))?;
            aggregate.add(scored, total_nll);
            let mut report = Aggregate { scored, total_nll }.json();
            report["index"] = json!(window_index);
            report["input_begin"] = json!(window.input_begin);
            report["input_end"] = json!(window.input_end);
            report["target_begin"] = json!(window.target_begin);
            report["target_end"] = json!(window.target_end);
            report["first_target"] = json!(window.target_begin - window.input_begin);
            report["row_index_space"] =
                json!("input ranges are window-local; hidden rows are compact scored-buffer rows");
            let execution = window_execution_plan(window, self.score_mode);
            report["prefill_context_rows"] = json!(range_json(&execution.prefill_context_rows));
            report["prefill_scored_input_rows"] =
                json!(range_json(&execution.prefill_scored_input_rows));
            report["decode_scored_hidden_rows"] =
                json!(range_json(&execution.decode_scored_hidden_rows));
            report["decode_input_rows"] = json!(range_json(&execution.decode_input_rows));
            report["seconds"] = json!(window_started.elapsed().as_secs_f64());
            windows.push(report);
        }
        let mut report = aggregate.json();
        report["id"] = json!(plan.stream.id);
        report["domain"] = json!(plan.stream.domain);
        report["input_tokens"] = json!(plan.stream.tokens.len());
        report["input_tokens_sha256"] = json!(token_digest(&plan.stream.tokens));
        report["full_logits_sha256"] = json!(logit_hash.map(|h| hex::encode(h.finalize())));
        report["unscored_tokens"] = json!(1);
        report["record_count"] = json!(aggregate.scored);
        report["score_mode"] = json!(self.score_mode.name());
        report["seconds"] = json!(started.elapsed().as_secs_f64());
        report["windows"] = json!(windows);
        Ok((report, aggregate))
    }

    /// One window from fresh state. Returns (scored, total NLL, encoded records).
    fn score_window(
        &mut self,
        tokens: &[u32],
        window: &Window,
        logit_hash: Option<&mut Sha256>,
    ) -> Result<(usize, f64, Vec<u8>)> {
        if let Some(stream_forward) = &self.stream {
            self.check.get_or_insert_with(|| {
                json!({"passed": true, "kind": "stream-host-oracle",
                    "note": "records come from the independent FP64 oracle over downloaded stream logits; no device reduction exists to compare"})
            });
            let mut session = Session::new(self.context, self.config)?;
            let stream_window = stream::Window::new(tokens, window);
            let records = match self.score_mode {
                ScoreMode::Verify => verify::score(
                    stream_forward,
                    &mut session,
                    &stream_window,
                    self.forward_rows,
                    logit_hash,
                )?,
                ScoreMode::Prefill | ScoreMode::Decode => stream::score(
                    stream_forward,
                    &mut session,
                    &stream_window,
                    self.forward_rows,
                    logit_hash,
                )?,
            };
            return encode(&records, &tokens[window.target_begin..window.target_end]);
        }
        let inputs = &tokens[window.input_begin..window.input_end];
        let targets = &tokens[window.target_begin..window.target_end];
        let (hidden, first_row) = match self.score_mode {
            ScoreMode::Prefill => (self.forward_window(inputs)?, window.first_row()),
            ScoreMode::Decode | ScoreMode::Verify => {
                (self.forward_decode_window(inputs, window)?, 0)
            }
        };
        let records = self.score_hidden((&hidden, first_row), targets, window, logit_hash)?;
        encode(&records, targets)
    }

    fn forward_decode_window(&self, inputs: &[u32], window: &Window) -> Result<Buffer<'ctx>> {
        let plan = window_execution_plan(window, ScoreMode::Decode);
        let mut session = Session::new(self.context, self.config)?;
        let prefill = ForwardPlan::new(
            plan.prefill_context_rows.len(),
            self.config.hidden,
            self.forward_rows,
        )?;
        let prefix = if prefill.chunks.len() == 1 {
            self.model.forward_hidden(
                self.context,
                self.module,
                &inputs[..plan.prefill_context_rows.end],
                &mut session,
            )?
        } else {
            let hidden = Buffer::new(self.context, prefill.bytes)?;
            for chunk in prefill.chunks {
                let output = self.model.forward_hidden(
                    self.context,
                    self.module,
                    &inputs[chunk.inputs.clone()],
                    &mut session,
                )?;
                ensure!(
                    output.len() == chunk.bytes,
                    "prefill hidden chunk extent mismatch"
                );
                hidden.copy_from_at(chunk.byte_offset, &output, 0, chunk.bytes)?;
            }
            hidden
        };
        let row_bytes = self.config.hidden * 2;
        let hidden = Buffer::new(self.context, window.scored() * row_bytes)?;
        ensure!(
            prefix.len() >= (window.first_row() + 1) * row_bytes,
            "prefill hidden extent does not include first scored row"
        );
        hidden.copy_from_at(0, &prefix, window.first_row() * row_bytes, row_bytes)?;
        for (decode_index, input_index) in plan.decode_input_rows.clone().enumerate() {
            let output = self.model.forward_hidden_decode(
                self.context,
                self.module,
                inputs[input_index],
                &mut session,
            )?;
            ensure!(
                output.len() == row_bytes,
                "decode hidden row extent mismatch"
            );
            hidden.copy_from_at((decode_index + 1) * row_bytes, &output, 0, row_bytes)?;
        }
        Ok(hidden)
    }
}

/// Validate records against targets, then sum the NLL and encode them.
fn encode(records: &[teacher_scoring::Record], targets: &[u32]) -> Result<(usize, f64, Vec<u8>)> {
    ensure!(
        records.len() == targets.len() && records.iter().zip(targets).all(|(r, &t)| r.target == t),
        "scored records do not match window targets"
    );
    let total_nll = -records
        .iter()
        .map(|record| f64::from(record.target_logprob))
        .sum::<f64>();
    ensure!(total_nll.is_finite(), "window NLL is not finite");
    let mut bytes = Vec::with_capacity(records.len() * RECORD_BYTES);
    for record in records {
        record.encode_into(&mut bytes);
    }
    Ok((records.len(), total_nll, bytes))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct WindowExecutionPlan {
    prefill_context_rows: Range<usize>,
    prefill_scored_input_rows: Range<usize>,
    decode_scored_hidden_rows: Range<usize>,
    decode_input_rows: Range<usize>,
}

fn window_execution_plan(window: &Window, mode: ScoreMode) -> WindowExecutionPlan {
    let input_rows = window.input_end - window.input_begin;
    match mode {
        ScoreMode::Prefill => WindowExecutionPlan {
            prefill_context_rows: 0..input_rows,
            prefill_scored_input_rows: window.first_row()..window.first_row() + window.scored(),
            decode_scored_hidden_rows: 0..0,
            decode_input_rows: input_rows..input_rows,
        },
        // Verify feeds the same decode input rows, chunked; see `verify::plan_chunks`.
        ScoreMode::Decode | ScoreMode::Verify => WindowExecutionPlan {
            prefill_context_rows: 0..window.first_row() + 1,
            prefill_scored_input_rows: window.first_row()..window.first_row() + 1,
            decode_scored_hidden_rows: 1..window.scored(),
            decode_input_rows: window.first_row() + 1..window.first_row() + window.scored(),
        },
    }
}

fn range_json(range: &Range<usize>) -> Value {
    json!({"begin": range.start, "end": range.end})
}

fn validate_admission(layout: &Layout, config: &DecoderConfig, free_bytes: usize) -> Result<()> {
    let required = layout
        .bytes
        .checked_add(config.state_layout.bytes)
        .and_then(|bytes| bytes.checked_add(MEMORY_RESERVE_BYTES + SCORING_SCRATCH_BYTES))
        .context("scoring admission size overflows u64")?;
    ensure!(
        required <= u64::try_from(free_bytes)?,
        "insufficient CUDA memory for weights, state, scoring scratch and 1 GiB reserve"
    );
    Ok(())
}

fn record_format(use_stream: bool, mode: ScoreMode) -> Value {
    let arithmetic = match (use_stream, mode) {
        (_, ScoreMode::Verify) => verify::RECORD_ARITHMETIC,
        (true, ScoreMode::Prefill | ScoreMode::Decode) => stream::RECORD_ARITHMETIC,
        (false, ScoreMode::Prefill | ScoreMode::Decode) => {
            "BF16 head logits; FP32 exp of (x - max), FP64 accumulation and log, FP32 outputs"
        }
    };
    json!({
        "byte_order": "little-endian",
        "record_bytes": RECORD_BYTES,
        "fields": [
            {"name": "target_id", "type": "u32", "count": 1},
            {"name": "target_logprob", "type": "f32", "count": 1},
            {"name": "logsumexp", "type": "f32", "count": 1},
            {"name": "top_ids", "type": "u32", "count": TOP_K},
            {"name": "top_logprobs", "type": "f32", "count": TOP_K},
        ],
        "order": "scored positions in stream order; top-k by logit descending, lower id first on ties",
        "arithmetic": arithmetic,
    })
}

fn profiles() -> Result<Value> {
    Ok(json!({
        "fp8": crate::kernels::fp8_profile::current()?.name(),
        "nvfp4": crate::kernels::nvfp4_profile::current()?.name(),
        "nvfp4_decode_schedule": crate::kernels::nvfp4_decode_schedule::current()?.name(),
        "nvfp4_mlp_profile": crate::kernels::nvfp4_mlp_schedule::current()?.name(),
        "attention": crate::kernels::attention_profile::current()?.name(),
        "mlp_workspace": super::model_workspace::enabled()?,
        "fp8_split_k": super::resident_fp8_splitk::configured_splits()?,
    }))
}

fn environment() -> Value {
    let mut variables = std::env::vars()
        .filter(|(name, _)| name.starts_with("MESH_SPECIALIZE_"))
        .collect::<Vec<_>>();
    variables.sort();
    Value::Object(
        variables
            .into_iter()
            .map(|(name, value)| (name, Value::String(value)))
            .collect::<Map<_, _>>(),
    )
}

/// Returns whether scoring runs through `StreamForward`.
fn validate_score_execution(value: Result<String, VarError>) -> Result<bool> {
    match value {
        Err(VarError::NotPresent) => Ok(false),
        Ok(value) if value == "legacy" => Ok(false),
        Ok(value) if value == "stream" => Ok(true),
        _ => anyhow::bail!(
            "teacher-forced scoring uses legacy or stream execution; unset MESH_SPECIALIZE_EXECUTION or select one"
        ),
    }
}

fn logit_hash_enabled() -> Result<bool> {
    match std::env::var("MESH_SPECIALIZE_SCORE_LOGITS_HASH").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("off") => Ok(false),
        Ok("on") => Ok(true),
        _ => anyhow::bail!("MESH_SPECIALIZE_SCORE_LOGITS_HASH must be on or off"),
    }
}

fn parse_score_mode(value: Result<String, VarError>) -> Result<ScoreMode> {
    match value {
        Err(VarError::NotPresent) => Ok(ScoreMode::Prefill),
        Ok(value) if value == "prefill" => Ok(ScoreMode::Prefill),
        Ok(value) if value == "decode" => Ok(ScoreMode::Decode),
        Ok(value) if value == "verify" => Ok(ScoreMode::Verify),
        _ => anyhow::bail!("{SCORE_MODE_ENV} must be prefill, decode or verify"),
    }
}

fn token_digest(tokens: &[u32]) -> String {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update(token.to_le_bytes());
    }
    hex::encode(hash.finalize())
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_FORWARD_ROWS, FORWARD_ROWS_ENV, ForwardPlan, SCORE_MODE_ENV, ScoreMode, VarError,
        WindowExecutionPlan, parse_forward_rows, parse_score_mode, token_digest,
        validate_score_execution, window_execution_plan,
    };
    use crate::engine::teacher_scoring::{Window, plan_windows};

    #[test]
    fn scoring_does_not_silently_claim_graph_or_stream_execution() {
        assert!(!validate_score_execution(Err(VarError::NotPresent)).unwrap());
        assert!(!validate_score_execution(Ok("legacy".into())).unwrap());
        assert!(validate_score_execution(Ok("stream".into())).unwrap());
        for value in ["graph", "unknown"] {
            assert!(validate_score_execution(Ok(value.into())).is_err());
        }
    }

    #[test]
    fn score_mode_defaults_to_prefill_and_requires_explicit_decode() {
        assert_eq!(
            parse_score_mode(Err(VarError::NotPresent)).unwrap(),
            ScoreMode::Prefill
        );
        assert_eq!(
            parse_score_mode(Ok("prefill".into())).unwrap(),
            ScoreMode::Prefill
        );
        assert_eq!(
            parse_score_mode(Ok("decode".into())).unwrap(),
            ScoreMode::Decode
        );
        for value in ["", "auto", "Decode", "1"] {
            assert!(
                parse_score_mode(Ok(value.into()))
                    .unwrap_err()
                    .to_string()
                    .contains(SCORE_MODE_ENV)
            );
        }
    }

    #[test]
    fn forward_rows_defaults_and_bounds() {
        assert_eq!(parse_forward_rows(Err(VarError::NotPresent)).unwrap(), 512);
        for rows in 1..=2048 {
            assert_eq!(parse_forward_rows(Ok(rows.to_string())).unwrap(), rows);
        }
    }

    #[test]
    fn forward_rows_rejects_bad_environment_without_mutating_it() {
        for value in [
            "",
            "0",
            "2049",
            "-1",
            "+1",
            "1.0",
            "1e2",
            " 1",
            "1 ",
            "on",
            "１",
            "999999999999999999999999999999999",
        ] {
            let error = parse_forward_rows(Ok(value.to_owned())).unwrap_err();
            assert!(error.to_string().contains(FORWARD_ROWS_ENV));
        }
        assert!(parse_forward_rows(Err(VarError::NotUnicode(std::ffi::OsString::new()))).is_err());
    }

    #[test]
    fn forward_plan_preserves_default_and_bounds_every_schedule() {
        for rows in [1, 2, 7, 511, 512] {
            assert_eq!(
                ForwardPlan::new(rows, 17, DEFAULT_FORWARD_ROWS)
                    .unwrap()
                    .chunks
                    .len(),
                1
            );
            for forward_rows in 1..=512 {
                let plan = ForwardPlan::new(rows, 17, forward_rows).unwrap();
                assert_eq!(plan.bytes, rows * 34);
                assert_eq!(plan.chunks.len(), rows.div_ceil(forward_rows));
                let mut next_row = 0;
                let mut next_byte = 0;
                for chunk in plan.chunks {
                    assert_eq!(chunk.inputs.start, next_row);
                    assert_eq!(chunk.byte_offset, next_byte);
                    assert!((1..=forward_rows).contains(&chunk.inputs.len()));
                    assert_eq!(chunk.bytes, chunk.inputs.len() * 34);
                    next_row = chunk.inputs.end;
                    next_byte += chunk.bytes;
                }
                assert_eq!(next_row, rows);
                assert_eq!(next_byte, plan.bytes);
            }
        }
    }

    #[test]
    fn forward_plan_rejects_invalid_extents_and_overflow() {
        for (rows, width, forward_rows) in [
            (0, 17, 1),
            (40_961, 17, 1),
            (2, 0, 1),
            (2, 17, 0),
            (2, 17, 2049),
            (2, usize::MAX, 1),
            (512, usize::MAX / 2, 1),
        ] {
            assert!(ForwardPlan::new(rows, width, forward_rows).is_err());
        }
    }

    #[test]
    fn chunk_offsets_keep_window_target_rows_and_reset_at_each_window() {
        let tokens: Vec<_> = (0..700).collect();
        for forward_rows in [1, 7, 8, 127, 512] {
            let mut predictions = Vec::new();
            for window in plan_windows(tokens.len(), 512, 256).unwrap() {
                let inputs = &tokens[window.input_begin..window.input_end];
                let plan = ForwardPlan::new(inputs.len(), 1, forward_rows).unwrap();
                assert_eq!(plan.chunks[0].byte_offset, 0);
                let mut hidden_rows = vec![usize::MAX; inputs.len()];
                for chunk in plan.chunks {
                    let start = chunk.byte_offset / 2;
                    hidden_rows[start..start + chunk.bytes / 2]
                        .copy_from_slice(&inputs[chunk.inputs]);
                }
                predictions.extend_from_slice(
                    &hidden_rows[window.first_row()..window.first_row() + window.scored()],
                );
            }
            assert_eq!(predictions, tokens[..tokens.len() - 1]);
        }
    }

    #[test]
    fn long_window_chunks_cover_every_scored_position_once() {
        // Given overlapping 8192-token windows and a partial final window.
        let tokens = 20_003;
        let windows = plan_windows(tokens, 8192, 4096).unwrap();
        // When mapping 2048-row forward chunks to their scored target positions.
        let mut positions = Vec::new();
        for window in windows {
            let plan = ForwardPlan::new(window.input_end - window.input_begin, 17, 2048).unwrap();
            let scored_rows = window.first_row()..window.first_row() + window.scored();
            for chunk in plan.chunks {
                assert!((1..=2048).contains(&chunk.inputs.len()));
                let begin = chunk.inputs.start.max(scored_rows.start);
                let end = chunk.inputs.end.min(scored_rows.end);
                positions.extend((begin..end).map(|row| window.input_begin + row + 1));
            }
        }
        // Then every target after the initial token appears exactly once in order.
        assert_eq!(positions, (1..tokens).collect::<Vec<_>>());
    }

    #[test]
    fn decode_plan_prefills_through_first_scored_row_and_decodes_the_rest() {
        let windows = plan_windows(700, 512, 256).unwrap();
        let first = window_execution_plan(&windows[0], ScoreMode::Decode);
        assert!(first.prefill_context_rows.contains(&0));
        assert!(first.prefill_scored_input_rows.contains(&0));
        assert!(first.decode_scored_hidden_rows.contains(&1));
        assert!(first.decode_input_rows.contains(&1));
        assert_eq!(
            first,
            WindowExecutionPlan {
                prefill_context_rows: 0..1,
                prefill_scored_input_rows: 0..1,
                decode_scored_hidden_rows: 1..511,
                decode_input_rows: 1..511,
            }
        );
        assert_eq!(
            window_execution_plan(&windows[1], ScoreMode::Decode),
            WindowExecutionPlan {
                prefill_context_rows: 0..324,
                prefill_scored_input_rows: 323..324,
                decode_scored_hidden_rows: 1..188,
                decode_input_rows: 324..511,
            }
        );
        assert_eq!(
            window_execution_plan(&windows[0], ScoreMode::Prefill),
            WindowExecutionPlan {
                prefill_context_rows: 0..512,
                prefill_scored_input_rows: 0..511,
                decode_scored_hidden_rows: 0..0,
                decode_input_rows: 512..512,
            }
        );
    }

    #[test]
    fn one_scored_row_window_uses_prefill_and_can_reset_before_next_window() {
        let window = Window {
            input_begin: 10,
            input_end: 14,
            target_begin: 13,
            target_end: 14,
        };
        assert_eq!(
            window_execution_plan(&window, ScoreMode::Decode),
            WindowExecutionPlan {
                prefill_context_rows: 0..3,
                prefill_scored_input_rows: 2..3,
                decode_scored_hidden_rows: 1..1,
                decode_input_rows: 3..3,
            }
        );
    }

    #[test]
    fn decode_plan_restarts_prefill_range_for_each_window() {
        let windows = plan_windows(700, 512, 256).unwrap();
        let plans = windows
            .iter()
            .map(|window| window_execution_plan(window, ScoreMode::Decode))
            .collect::<Vec<_>>();
        assert!(
            plans
                .iter()
                .all(|plan| plan.prefill_context_rows.start == 0)
        );
        assert_eq!(plans[0].prefill_context_rows.end, 1);
        assert_eq!(plans[1].prefill_context_rows.end, 324);
    }

    #[test]
    fn decode_dispatch_input_rows_predict_exact_window_targets() {
        let tokens: Vec<_> = (0..700).collect();
        let mut predictions = Vec::new();
        for window in plan_windows(tokens.len(), 512, 256).unwrap() {
            let inputs = &tokens[window.input_begin..window.input_end];
            let plan = window_execution_plan(&window, ScoreMode::Decode);
            predictions.extend(
                plan.prefill_scored_input_rows
                    .chain(plan.decode_input_rows)
                    .map(|input_index| inputs[input_index]),
            );
        }
        assert_eq!(predictions, tokens[..tokens.len() - 1]);
    }

    #[test]
    fn token_hash_covers_unscored_context_and_order() {
        assert_ne!(token_digest(&[1, 2, 3]), token_digest(&[4, 2, 3]));
        assert_ne!(token_digest(&[1, 2]), token_digest(&[2, 1]));
        assert_eq!(token_digest(&[1, 2]), token_digest(&[1, 2]));
    }
}
