use super::*;
use crate::{
    engine::executor::{Decision, SerialBackend},
    kernels::cuda::launch_profile,
};
use std::task::Poll;

pub(super) struct Work {
    pub tokens: Vec<u32>,
    pub outputs: usize,
}

impl Work {
    pub fn new(tokens: &[u32], outputs: usize) -> Self {
        Self {
            tokens: tokens.to_vec(),
            outputs,
        }
    }
}

pub(super) struct Backend<'a, 'm, 'w, 'ctx> {
    pub stream: &'a StreamForward<'m, 'w, 'ctx>,
    pub config: &'a crate::kernels::DecoderConfig,
    pub cache: CachedPrefill<'ctx>,
}

fn counter(report: &Value, name: &str) -> Result<u64> {
    report[name]
        .as_u64()
        .ok_or_else(|| anyhow!("missing cache counter {name}"))
}

fn execute(backend: &mut Backend<'_, '_, '_, '_>, work: &Work) -> Result<Value> {
    let start = Instant::now();
    let before = backend.cache.report();
    let (mut session, first) =
        backend
            .cache
            .forward(backend.stream, backend.config, &work.tokens)?;
    let ttft = start.elapsed().as_secs_f64();
    let after = backend.cache.report();
    let mut generated = vec![first];
    let mut token = first;
    for _ in 1..work.outputs {
        token = backend.stream.forward(&[token], &mut session, false)?.token;
        generated.push(token);
    }
    let retired = backend.stream.retire_boundary_readers()?;
    backend.stream.context.synchronize()?;
    let reused =
        counter(&after, "restored_prompt_tokens")? - counter(&before, "restored_prompt_tokens")?;
    let computed =
        counter(&after, "computed_prompt_tokens")? - counter(&before, "computed_prompt_tokens")?;
    ensure!(
        usize::try_from(reused + computed)? == work.tokens.len(),
        "prefill accounting mismatch"
    );
    Ok(
        json!({"prompt_token_ids":work.tokens,"generated_token_ids":generated,
        "reused_prompt_tokens":reused,"computed_prefill_tokens":computed,"ttft_seconds":ttft,
        "identity_check":if reused > 0 { "matched-and-restored" } else { "no-restorable-match" },
        "evictions":counter(&after,"evictions")?-counter(&before,"evictions")?,
        "readers_after_retire":retired,"cache":after}),
    )
}

impl SerialBackend for Backend<'_, '_, '_, '_> {
    type Work = Work;
    type Handle = Option<Value>;
    type Output = Value;
    type Receipt = Decision;
    type Error = anyhow::Error;

    fn submit(&mut self, work: &mut Work) -> Result<Self::Handle> {
        let context = self.stream.context;
        let (mut output, first) = launch_profile::capture_first(context, || execute(self, work))?;
        output["first_kernel"] = first;
        Ok(Some(output))
    }
    fn poll(&mut self, _: &mut Work, handle: &mut Self::Handle) -> Result<Poll<Value>> {
        Ok(Poll::Ready(handle.take().ok_or_else(|| {
            anyhow!("sequence output already consumed")
        })?))
    }
    fn finish(
        &mut self,
        _: &mut Work,
        _: &mut Self::Handle,
        _: &mut Value,
        decision: Decision,
    ) -> Result<Decision> {
        self.stream.context.synchronize()?;
        Ok(decision)
    }
    fn drain(&mut self) -> Result<()> {
        self.stream.retire_boundary_readers()?;
        self.stream.context.synchronize()
    }
}
