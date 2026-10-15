use super::{MAX_PROMPT_ROWS, copy_hidden_rows, hidden_bytes, validate_hidden_extent};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    resident_mtp,
    resident_native_mtp_forward::{self, ChainRoutes, TokenChain, TokenMode},
};
use anyhow::{Context as _, Result, bail, ensure};

pub(in crate::kernels::cuda) enum Draft<'m, 'w, 'ctx> {
    Legacy(&'m resident_mtp::Model<'w, 'ctx>),
    Native(&'m resident_native_mtp_forward::Model<'w, 'ctx>),
}

pub(in crate::kernels::cuda) struct Output<'ctx> {
    pub(in crate::kernels::cuda) hidden: Buffer<'ctx>,
    pub(in crate::kernels::cuda) token: u32,
    pub(in crate::kernels::cuda) past: usize,
}

const NATIVE_WIDTH: usize = 5_120;
const NATIVE_MAX_ROWS: usize = 5;

impl Draft<'_, '_, '_> {
    /// Advance the draft cache by `tokens` without producing a proposal.
    /// Native direct rows skip the proposal head; other paths run `forward`.
    pub(in crate::kernels::cuda) fn forward_hidden<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        tokens: &[u32],
        hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
    ) -> Result<(Buffer<'ctx>, usize)> {
        match self {
            Self::Native(model) if tokens.len() == 1 || tokens.len() == NATIVE_MAX_ROWS => {
                model.forward_hidden(context, module, tokens, hidden, session)
            }
            _ => {
                let output = self.forward(context, module, tokens, hidden, session)?;
                Ok((output.hidden, output.past))
            }
        }
    }

    /// Wide-row `target_hidden` + `forward_hidden` for opt-in draft prefill
    /// (`MESH_SPECIALIZE_MTP_DRAFT_PREFILL_ROWS`); native drafts only.
    pub(in crate::kernels::cuda) fn forward_hidden_wide<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        tokens: &[u32],
        raw: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
    ) -> Result<(Buffer<'ctx>, usize)> {
        let Self::Native(model) = self else {
            anyhow::bail!("wide draft prefill requires the native MTP draft");
        };
        let normalized = model.target_hidden_wide(context, module, raw, tokens.len())?;
        model.forward_hidden_wide(context, module, tokens, &normalized, session)
    }

    pub(in crate::kernels::cuda) fn token_mode(&self) -> TokenMode {
        match self {
            Self::Native(model) => model.token_mode(),
            Self::Legacy(_) => TokenMode::Host,
        }
    }

    /// Legacy drafts never allocate a native proposal chain.
    pub(in crate::kernels::cuda) fn token_chain<'ctx>(
        &self,
        context: &'ctx Context,
        capacity: usize,
    ) -> Result<TokenChain<'ctx>> {
        match self {
            Self::Native(model) => model.token_chain(context, capacity),
            Self::Legacy(_) => bail!("device token chains require the native MTP draft"),
        }
    }

    /// Wrap the whole existing forward, including serial prompt adaptation, in
    /// one output-only seed route. Placeholder selections never enter the cache.
    pub(in crate::kernels::cuda) fn forward_to_chain<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        tokens: &[u32],
        hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
        chain: &mut TokenChain<'_>,
    ) -> Result<(Buffer<'ctx>, usize)> {
        let Self::Native(model) = self else {
            bail!("device token chains require the native MTP draft");
        };
        let routes: ChainRoutes<'_, '_, '_, '_, '_> = model.route_chain_seed(context, chain)?;
        let output = self.forward(context, module, tokens, hidden, session)?;
        routes.complete();
        Ok((output.hidden, output.past))
    }

    /// One M=1 step of a device token chain (native drafts only); the proposal
    /// stays on the device until `read_chain`. Returns the hidden row and `past`.
    pub(in crate::kernels::cuda) fn forward_chained<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
        chain: &mut TokenChain<'_>,
    ) -> Result<(Buffer<'ctx>, usize)> {
        let Self::Native(model) = self else {
            bail!("device token chains require the native MTP draft");
        };
        model.forward_chained(context, module, hidden, session, chain)
    }

    pub(in crate::kernels::cuda) fn forward_suffix_start<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        seed: u32,
        hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
        chain: &mut TokenChain<'_>,
    ) -> Result<(Buffer<'ctx>, usize)> {
        let Self::Native(model) = self else {
            bail!("device token chains require the native MTP draft");
        };
        let routes = model.route_chain_suffix(context, chain)?;
        let output = self.forward(context, module, &[seed], hidden, session)?;
        routes.complete();
        Ok((output.hidden, output.past))
    }

    /// Consume the current generation with one validated proposal-prefix read.
    pub(in crate::kernels::cuda) fn read_chain(
        &self,
        chain: &mut TokenChain<'_>,
        count: usize,
    ) -> Result<Vec<u32>> {
        let Self::Native(model) = self else {
            bail!("device token chains require the native MTP draft");
        };
        model.read_chain(chain, count)
    }

    pub(in crate::kernels::cuda) fn target_hidden<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        raw: &Buffer<'_>,
        rows: usize,
    ) -> Result<Buffer<'ctx>> {
        match self {
            Self::Legacy(model) => model.target_hidden(context, module, raw, rows),
            Self::Native(model) => {
                if native_direct(rows)? {
                    return model.target_hidden(context, module, raw, rows);
                }
                validate_hidden_extent(raw.len(), rows, NATIVE_WIDTH)?;
                let normalized = Buffer::new(context, hidden_bytes(rows, NATIVE_WIDTH)?)?;
                let row_bytes = hidden_bytes(1, NATIVE_WIDTH)?;
                for row in 0..rows {
                    let input = copy_hidden_rows(context, raw, rows, row, 1, NATIVE_WIDTH)?;
                    let output = model.target_hidden(context, module, &input, 1)?;
                    normalized.copy_from_at(row * row_bytes, &output, 0, row_bytes)?;
                }
                Ok(normalized)
            }
        }
    }

    pub(in crate::kernels::cuda) fn forward<'ctx>(
        &self,
        context: &'ctx Context,
        module: &Module<'_>,
        tokens: &[u32],
        hidden: &Buffer<'_>,
        session: &mut resident_mtp::Session<'ctx>,
    ) -> Result<Output<'ctx>> {
        match self {
            Self::Legacy(model) => {
                let output = model.forward(context, module, tokens, hidden, session)?;
                Ok(Output {
                    hidden: output.hidden,
                    token: output.token,
                    past: output.past,
                })
            }
            Self::Native(model) => {
                if native_direct(tokens.len())? {
                    let output = model.forward(context, module, tokens, hidden, session)?;
                    return Ok(Output {
                        hidden: output.hidden,
                        token: output.token,
                        past: output.past,
                    });
                }
                validate_hidden_extent(hidden.len(), tokens.len(), NATIVE_WIDTH)?;
                let expected_past = session
                    .cursor
                    .past()
                    .checked_add(tokens.len())
                    .context("native draft prefill cursor overflows usize")?;
                ensure!(
                    expected_past <= session.cursor.capacity(),
                    "native draft prefill exceeds capacity"
                );
                let output_hidden =
                    Buffer::new(context, hidden_bytes(tokens.len(), NATIVE_WIDTH)?)?;
                let row_bytes = hidden_bytes(1, NATIVE_WIDTH)?;
                let serial_cursor = session.cursor.fork()?;
                let transaction = session.cursor.begin(tokens.len())?;
                let mut serial_session = resident_native_mtp_forward::Session {
                    state: session.state.fork(context)?,
                    cursor: serial_cursor,
                };
                let mut last_token = None;
                for (row, &token) in tokens.iter().enumerate() {
                    let input =
                        copy_hidden_rows(context, hidden, tokens.len(), row, 1, NATIVE_WIDTH)?;
                    // Only the final row's proposal is used; earlier rows skip the head.
                    let row_hidden = if row + 1 < tokens.len() {
                        model
                            .forward_hidden(context, module, &[token], &input, &mut serial_session)?
                            .0
                    } else {
                        let output = model.forward(
                            context,
                            module,
                            &[token],
                            &input,
                            &mut serial_session,
                        )?;
                        last_token = Some(output.token);
                        output.hidden
                    };
                    validate_hidden_extent(row_hidden.len(), 1, NATIVE_WIDTH)?;
                    output_hidden.copy_from_at(row * row_bytes, &row_hidden, 0, row_bytes)?;
                }
                ensure!(
                    serial_session.cursor.past() == expected_past,
                    "native draft serial prefill cursor differs"
                );
                let token = last_token.context("native draft prefill produced no token")?;
                session.state = serial_session.state;
                let past = transaction.commit();
                Ok(Output {
                    hidden: output_hidden,
                    token,
                    past,
                })
            }
        }
    }
}

fn native_direct(rows: usize) -> Result<bool> {
    ensure!(
        (1..=MAX_PROMPT_ROWS).contains(&rows),
        "native draft rows are out of range"
    );
    Ok(rows <= NATIVE_MAX_ROWS)
}

#[cfg(test)]
mod tests {
    use super::native_direct;

    #[test]
    fn native_prefill_uses_whole_steps_when_rows_exceed_forward_limit() {
        let rows = [1, 2, 3, 4, 5, 6, 512];
        let routes: Vec<bool> = rows
            .into_iter()
            .map(|rows| native_direct(rows).unwrap())
            .collect();
        assert_eq!(routes, [true, true, true, true, true, false, false]);
    }

    #[test]
    fn native_prefill_rejects_empty_and_oversized_inputs() {
        let results = [0, 32_768, usize::MAX].map(native_direct);
        assert!(results.into_iter().all(|result| result.is_err()));
    }
}
