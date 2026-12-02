use super::super::{
    BF16_BYTES, ChainCompletion, HIDDEN, Model, PROPOSAL_ROWS,
    device_tokens::{self, ChainSlot},
    drain_chain_context,
};
use crate::kernels::cuda::{
    driver::{Buffer, Context, Module},
    native_mtp_q4_operator::resident::launch::{self as q4_launch, DeviceInput as Q4DeviceInput},
};
use anyhow::{Context as _, Result, ensure};

pub(super) fn run<'a>(
    model: &Model<'_, '_>,
    context: &'a Context,
    module: &Module<'_>,
    hidden: Buffer<'a>,
) -> Result<(Buffer<'a>, Vec<u16>, usize, u32)> {
    super::super::checks::validate_proposal_parent(model)?;
    let rows = hidden.len() / (HIDDEN * BF16_BYTES);
    // One row (every M=1 draft step) is already the last row: the head reads it in place.
    let copied = last_row(context, &hidden, rows, HIDDEN)?;
    let head_completion = ChainCompletion::new(|| drain_chain_context(context));
    let logits = q4_launch::run_device_input(Q4DeviceInput {
        context,
        module,
        resident: model.native,
        view: &model.native.views().proposal_head,
        input: copied.as_ref().unwrap_or(&hidden),
    })?;
    if let Some(slot) = model.chain.get() {
        let completion = ChainCompletion::new(|| drain_chain_context(context));
        enqueue_chained(model, context, module, &logits, slot)?;
        completion.complete();
        head_completion.complete();
        // The proposal stays on the device; `Model::read_chain` decodes it. The
        // seed/recursive wrappers expose only hidden and past, never these
        // placeholder row and token fields.
        return Ok((hidden, Vec::new(), 0, 0));
    }
    let (logits_words, proposal_row) = match &model.selector {
        Some(selector) => {
            // Ordered readback: the target's GDN fold may still run on its own stream.
            let selection = selector.borrow_mut().select_ordered(module, &logits)?;
            (Vec::new(), usize::try_from(selection.token)?)
        }
        None => {
            let words = download_words(&logits, PROPOSAL_ROWS)?;
            let row = first_argmax(&words)?;
            (words, row)
        }
    };
    let target = model
        .native
        .views()
        .proposal_tokens
        .target_id(proposal_row)
        .context("native proposal row is missing from target token map")?;
    head_completion.complete();
    Ok((hidden, logits_words, proposal_row, target.value()))
}

/// Device token chain step: the greedy record goes to `slot.record`, then
/// `native_mtp_proposal_token` writes its target id (or the in-vocabulary
/// placeholder for a rejected record) to `slot.id` and its flag to `slot.flag`,
/// with no drain or readback (the context pool on).
fn enqueue_chained(
    model: &Model<'_, '_>,
    context: &Context,
    module: &Module<'_>,
    logits: &Buffer<'_>,
    slot: ChainSlot,
) -> Result<()> {
    let selector = model
        .selector
        .as_ref()
        .context("device token chain requires device proposal selection")?;
    let map = model
        .device_map
        .as_ref()
        .context("device token chain requires the device proposal map")?;
    if crate::kernels::mtp_ops::decode_bookkeeping()? {
        let outputs = device_tokens::proposal_outputs(context, map, slot)?;
        selector
            .borrow_mut()
            .enqueue(module, logits, slot.record, Some(outputs))
    } else {
        selector
            .borrow_mut()
            .enqueue(module, logits, slot.record, None)?;
        device_tokens::enqueue_token(context, module, map, slot)
    }
}

/// A copy of the last of `rows` rows, or `None` when `input` is that single row
/// and can be read in place. Both cases check the same context and extent.
fn last_row<'a>(
    context: &'a Context,
    input: &Buffer<'_>,
    rows: usize,
    width: usize,
) -> Result<Option<Buffer<'a>>> {
    ensure!(
        rows > 0 && input.belongs_to(context) && input.len() == rows * width * BF16_BYTES,
        "native MTP final hidden extent mismatch"
    );
    if reads_in_place(rows) {
        return Ok(None);
    }
    let row_bytes = width
        .checked_mul(BF16_BYTES)
        .context("native MTP final hidden row extent overflow")?;
    let offset = rows
        .checked_sub(1)
        .and_then(|last| last.checked_mul(row_bytes))
        .context("native MTP final hidden offset overflow")?;
    let output = Buffer::new(context, row_bytes)?;
    output.copy_from_at(0, input, offset, row_bytes)?;
    Ok(Some(output))
}

/// A one-row hidden is its own last row, so the proposal head needs no copy.
const fn reads_in_place(rows: usize) -> bool {
    rows == 1
}

fn download_words(input: &Buffer<'_>, count: usize) -> Result<Vec<u16>> {
    let bytes = count
        .checked_mul(BF16_BYTES)
        .context("native proposal logits extent overflow")?;
    ensure!(
        input.len() == bytes,
        "native proposal logits extent mismatch"
    );
    let mut encoded = vec![0; bytes];
    input.download(&mut encoded)?;
    Ok(encoded
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect())
}

pub(in crate::kernels::cuda::resident_native_mtp_forward) fn first_argmax(
    logits: &[u16],
) -> Result<usize> {
    ensure!(
        logits.len() == PROPOSAL_ROWS,
        "native proposal logits row count mismatch"
    );
    let mut winner = None;
    let mut best = f32::NEG_INFINITY;
    for (row, &bits) in logits.iter().enumerate() {
        let score = f32::from_bits(u32::from(bits) << 16);
        ensure!(
            score.is_finite(),
            "native proposal logits contain nonfinite values"
        );
        if score > best {
            best = score;
            winner = Some(row);
        }
    }
    winner.context("native proposal logits are empty")
}

#[cfg(test)]
mod tests {
    use super::{first_argmax, reads_in_place};

    #[test]
    fn only_a_single_hidden_row_skips_the_last_row_copy() {
        assert!(reads_in_place(1));
        for rows in 2..=5 {
            assert!(!reads_in_place(rows), "{rows} rows must copy the last row");
        }
    }

    #[test]
    fn shortlist_argmax_keeps_the_first_tied_row() {
        let mut logits = vec![0x0000_u16; 131_072];
        logits[3] = 0x3f80;
        logits[19] = 0x3f80;

        let winner = first_argmax(&logits).expect("finite proposal logits");

        assert_eq!(winner, 3);
    }

    #[test]
    fn shortlist_argmax_rejects_nonfinite_logits() {
        let mut logits = vec![0x0000_u16; 131_072];
        logits[9] = 0x7f80;

        let result = first_argmax(&logits);

        assert!(result.is_err());
    }
}
