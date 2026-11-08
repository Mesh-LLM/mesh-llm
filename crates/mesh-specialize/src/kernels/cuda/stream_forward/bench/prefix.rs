//! Opt-in ordinary raw-request prefill using independently restored checkpoints.
use super::super::{
    StreamForward, StreamOutput,
    prefix_checkpoint::{Continuation, PrefixCheckpoint},
};
use crate::{
    engine::prefix_cache::{PrefixCache, PrefixIdentity},
    kernels::{
        DecoderConfig,
        cuda::{driver::Buffer, resident_model::Session},
    },
};
use anyhow::{Context as _, Result, ensure};
use serde::Deserialize;

pub(super) const ENV: &str = "MESH_SPECIALIZE_PREFIX_CACHE";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::kernels::cuda::stream_forward) struct Limits {
    pub max_entries: usize,
    pub max_bytes: usize,
}

pub(super) fn current() -> Result<Option<Limits>> {
    match std::env::var(ENV) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(value) if value == "off" => Ok(None),
        Ok(value) => Ok(Some(serde_json::from_str(&value)?)),
        Err(error) => Err(error.into()),
    }
}

fn reusable(prefix: usize, request: usize, chunk: usize) -> bool {
    prefix == request || prefix.is_multiple_of(chunk)
}

pub(in crate::kernels::cuda::stream_forward) struct CachedPrefill<'ctx> {
    identity: PrefixIdentity,
    cache: PrefixCache<PrefixCheckpoint<'ctx>>,
    restored_tokens: usize,
    computed_tokens: usize,
    restored_requests: usize,
}

impl<'ctx> CachedPrefill<'ctx> {
    pub(in crate::kernels::cuda::stream_forward) fn new(
        identity: PrefixIdentity,
        limits: Limits,
    ) -> Result<Self> {
        Ok(Self {
            identity,
            cache: PrefixCache::new(limits.max_entries, limits.max_bytes)?,
            restored_tokens: 0,
            computed_tokens: 0,
            restored_requests: 0,
        })
    }

    pub(in crate::kernels::cuda::stream_forward) fn forward(
        &mut self,
        stream: &StreamForward<'_, '_, 'ctx>,
        config: &DecoderConfig,
        tokens: &[u32],
    ) -> Result<(Session<'ctx>, u32)> {
        ensure!(!tokens.is_empty(), "cached prefill requires prompt tokens");
        stream.retire_boundary_readers()?;
        let hit = self
            .cache
            .lookup(&self.identity, tokens)
            .filter(|entry| reusable(entry.prefix_len, tokens.len(), stream.max_rows()))
            .map(|entry| entry.payload.restore(stream, &self.identity, tokens))
            .transpose()?;
        let hidden_bytes = tokens
            .len()
            .checked_mul(stream.hidden_width())
            .and_then(|v| v.checked_mul(2))
            .context("prefix hidden extent overflow")?;
        let (mut session, hidden, first) = match hit {
            Some(restored) => {
                self.restored_requests += 1;
                self.restored_tokens += restored.session.cursor.past();
                match restored.continuation {
                    Continuation::Selected(token) => return Ok((restored.session, token)),
                    Continuation::Suffix { first } => {
                        let hidden = Buffer::new(stream.context, hidden_bytes)?;
                        hidden.copy_from_at(
                            0,
                            &restored.prefix_hidden,
                            0,
                            restored.prefix_hidden.len(),
                        )?;
                        stream.context.synchronize()?;
                        (restored.session, hidden, first)
                    }
                }
            }
            None => (
                Session::new(stream.context, config)?,
                Buffer::new(stream.context, hidden_bytes)?,
                0,
            ),
        };
        let mut final_output: Option<StreamOutput> = None;
        for begin in (first..tokens.len()).step_by(stream.max_rows()) {
            let end = (begin + stream.max_rows()).min(tokens.len());
            if end == tokens.len() {
                final_output =
                    Some(stream.forward_prompt_chunk(&tokens[begin..end], &mut session, false)?);
            } else {
                stream.prefill(&tokens[begin..end], &mut session)?;
            }
            stream.export_hidden_into(
                0,
                end - begin,
                &hidden,
                begin * stream.hidden_width() * 2,
            )?;
        }
        self.computed_tokens += tokens.len() - first;
        let output = final_output.context("cached prefill terminal selection missing")?;
        let checkpoint = PrefixCheckpoint::capture(
            stream,
            self.identity.clone(),
            tokens,
            &mut session,
            &hidden,
            &output,
        )?;
        checkpoint.insert(&mut self.cache)?;
        Ok((session, output.token))
    }

    /// Drop the entry a lookup for `tokens` would select; returns its prefix length.
    pub(in crate::kernels::cuda::stream_forward) fn retire(
        &mut self,
        tokens: &[u32],
    ) -> Result<Option<usize>> {
        self.cache.retire(&self.identity, tokens)
    }

    pub(in crate::kernels::cuda::stream_forward) fn report(&self) -> serde_json::Value {
        let counters = self.cache.counters();
        serde_json::json!({"hits":self.restored_requests,"lookup_matches":counters.hits,"misses":counters.misses,"insertions":counters.insertions,
            "evictions":counters.evictions,"payload_bytes":self.cache.bytes(),"restored_prompt_tokens":self.restored_tokens,
            "computed_prompt_tokens":self.computed_tokens,"scope":"ordinary raw requests; immutable target state and full-prefix hidden; no draft reuse"})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_reuse_preserves_cold_chunk_partition() {
        assert!(reusable(2047, 2047, 2048));
        assert!(reusable(2048, 2049, 2048));
        assert!(reusable(4096, 8192, 2048));
        assert!(!reusable(2047, 2049, 2048));
        assert!(!reusable(2049, 4096, 2048));
    }

    #[test]
    fn cache_limits_reject_unrecognized_and_impossible_requests() {
        let limits: Limits =
            serde_json::from_str(r#"{"max_entries":1,"max_bytes":1048576}"#).unwrap();
        let identity = PrefixIdentity::new("weights", "arithmetic", "bf16", "geometry").unwrap();
        assert!(CachedPrefill::new(identity.clone(), limits).is_ok());
        assert!(
            CachedPrefill::new(
                identity,
                Limits {
                    max_entries: 0,
                    max_bytes: 1
                }
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<Limits>(r#"{"max_entries":1,"max_bytes":1,"extra":true}"#)
                .is_err()
        );
    }
}
