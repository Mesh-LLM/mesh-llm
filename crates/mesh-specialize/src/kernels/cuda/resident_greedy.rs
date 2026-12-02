//! Exact greedy selection with persistent reduction scratch and a 16-byte readback.
use super::{
    driver::{Buffer, Context, Module},
    resident_workspace::{RegionSpan, ResidentWorkspace},
};
use crate::engine::workspace::WorkspaceLayout;
use anyhow::{Result, ensure};
use std::ffi::c_void;

pub(super) struct Selector<'ctx> {
    context: &'ctx Context,
    vocabulary: usize,
    workspace: ResidentWorkspace<'ctx>,
    /// Region spans resolved once at construction; every lease reuses them.
    partials: RegionSpan,
    result: RegionSpan,
}
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Selection {
    pub token: u32,
    pub bits: u16,
}
impl<'ctx> Selector<'ctx> {
    pub(super) fn new(context: &'ctx Context, vocabulary: usize) -> Result<Self> {
        ensure!(
            (1..=262144).contains(&vocabulary),
            "invalid greedy vocabulary"
        );
        let workspace = ResidentWorkspace::new(context, selector_layout(vocabulary)?)?;
        let partials = workspace.resolve("partials")?;
        let result = workspace.resolve("result")?;
        ensure!(
            result.bytes() == RECORD_BYTES,
            "greedy result region is not one record"
        );
        Ok(Self {
            context,
            vocabulary,
            workspace,
            partials,
            result,
        })
    }
    pub(super) fn select(&mut self, module: &Module<'_>, logits: &Buffer<'_>) -> Result<Selection> {
        let result = self.inspect(module, logits)?;
        ensure!(result[1] == 0, "nonfinite logit at {}", result[2]);
        Ok(Selection {
            token: result[0],
            bits: result[3] as u16,
        })
    }
    /// `select` without draining the whole context: with the pool on, the lease closes
    /// without a synchronize and the synchronous readback waits only for the legacy
    /// stream that ran the selection kernels. Work queued on other streams (the target's
    /// GDN fold) keeps running. Same kernels, same record and token as `select`.
    pub(super) fn select_ordered(
        &mut self,
        module: &Module<'_>,
        logits: &Buffer<'_>,
    ) -> Result<Selection> {
        let result = self.read_selection(module, logits, false)?;
        ensure!(result[1] == 0, "nonfinite logit at {}", result[2]);
        Ok(Selection {
            token: result[0],
            bits: result[3] as u16,
        })
    }

    /// Diagnostic status readback; invalid values never become selected tokens.
    pub(super) fn inspect(&mut self, module: &Module<'_>, logits: &Buffer<'_>) -> Result<[u32; 4]> {
        self.read_selection(module, logits, true)
    }

    /// Launch the selection and read its record. `drain` synchronizes the context before
    /// the readback; otherwise the lease closes as `complete_unless_pooled` does.
    fn read_selection(
        &mut self,
        module: &Module<'_>,
        logits: &Buffer<'_>,
        drain: bool,
    ) -> Result<[u32; 4]> {
        self.validate(module, logits)?;
        let vocabulary = u32::try_from(self.vocabulary)?;
        let (partials_span, result_span) = (self.partials, self.result);
        let step = self.workspace.begin_step()?;
        let partials = step.span(partials_span)?.pointer();
        let result = step.span(result_span)?.pointer();
        launch_selection(
            module,
            [logits.pointer(), partials, result],
            vocabulary,
            None,
        )?;
        if drain {
            step.complete()?;
        } else {
            step.complete_unless_pooled()?;
        }
        let mut bytes = [0_u8; RECORD_BYTES];
        self.workspace.read_span(result_span, &mut bytes)?;
        check_record(record_words(&bytes), vocabulary)
    }

    /// Enqueue the selection into `result`, four caller-owned device `u32` words that
    /// must stay live until the caller's later stream-ordered readback, which checks
    /// the record with `selected_row`. No readback happens here, and with the context
    /// pool on the lease closes without a drain (later launches share the stream).
    pub(super) fn enqueue(
        &mut self,
        module: &Module<'_>,
        logits: &Buffer<'_>,
        result: u64,
        proposal: Option<[u64; 3]>,
    ) -> Result<()> {
        self.validate(module, logits)?;
        let vocabulary = u32::try_from(self.vocabulary)?;
        let partials_span = self.partials;
        let step = self.workspace.begin_step()?;
        let partials = step.span(partials_span)?.pointer();
        launch_selection(
            module,
            [logits.pointer(), partials, result],
            vocabulary,
            proposal,
        )?;
        step.complete_unless_pooled()
    }

    fn validate(&self, module: &Module<'_>, logits: &Buffer<'_>) -> Result<()> {
        ensure!(
            module.belongs_to(self.context) && logits.belongs_to(self.context),
            "greedy context mismatch"
        );
        ensure!(
            logits.len() == self.vocabulary * 2,
            "greedy logit extent mismatch"
        );
        Ok(())
    }
}

/// One selection record: four little-endian `u32` words.
const RECORD_BYTES: usize = 16;

/// The persistent scratch plan: per-tile partial records and one result record.
fn selector_layout(vocabulary: usize) -> Result<WorkspaceLayout> {
    WorkspaceLayout::new(
        8192,
        [
            ("partials".into(), vocabulary.div_ceil(1024) * 16),
            ("result".into(), RECORD_BYTES),
        ],
    )
}

fn record_words(bytes: &[u8; RECORD_BYTES]) -> [u32; 4] {
    std::array::from_fn(|i| {
        u32::from_le_bytes([
            bytes[i * 4],
            bytes[i * 4 + 1],
            bytes[i * 4 + 2],
            bytes[i * 4 + 3],
        ])
    })
}

/// Launch the tile and finish kernels on the legacy stream. The caller holds the
/// workspace lease that owns `partials` until both kernels have run.
fn launch_selection(
    module: &Module<'_>,
    [mut source, mut partials, mut result]: [u64; 3],
    mut vocabulary: u32,
    proposal: Option<[u64; 3]>,
) -> Result<()> {
    let mut tiles = vocabulary.div_ceil(1024);
    let mut tile_args = [
        (&mut source as *mut u64).cast::<c_void>(),
        (&mut partials as *mut u64).cast(),
        (&mut vocabulary as *mut u32).cast(),
    ];
    // SAFETY: Validated contiguous BF16 input and planned tile records remain
    // live until lease completion. Both kernels use the same ordered stream; a
    // lease closed without a drain (pool on) leaves freed inputs parked in the
    // pool, whose reuse is ordered after these kernels on that stream.
    unsafe {
        module.function("greedy_bf16_tiles")?.launch(
            [tiles, 1, 1],
            [128, 1, 1],
            0,
            &mut tile_args,
        )?;
    }
    if let Some([mut map, mut id, mut flag]) = proposal {
        let mut args = [
            (&mut partials as *mut u64).cast::<c_void>(),
            (&mut result as *mut u64).cast(),
            (&mut map as *mut u64).cast(),
            (&mut id as *mut u64).cast(),
            (&mut flag as *mut u64).cast(),
            (&mut vocabulary as *mut u32).cast(),
        ];
        // SAFETY: The same ordered tile records and result span are live. The
        // caller supplies the validated vocabulary map and two disjoint chain words.
        return unsafe {
            module.function("native_mtp_greedy_finish")?.launch(
                [1, 1, 1],
                [128, 1, 1],
                0,
                &mut args,
            )
        };
    }
    let mut finish_args = [
        (&mut partials as *mut u64).cast::<c_void>(),
        (&mut result as *mut u64).cast(),
        (&mut tiles as *mut u32).cast(),
    ];
    // SAFETY: Every tile record is initialized by the preceding launch, and
    // `result` (the workspace region, or a caller slot kept live through its
    // readback) has four writable u32 words. Error drop drains work.
    unsafe {
        module.function("greedy_bf16_finish")?.launch(
            [1, 1, 1],
            [128, 1, 1],
            0,
            &mut finish_args,
        )?;
    }
    Ok(())
}

/// The status checks every readback applies before a record is used.
fn check_record(words: [u32; 4], vocabulary: u32) -> Result<[u32; 4]> {
    ensure!(words[1] <= 1, "invalid GPU greedy status");
    if words[1] == 0 {
        ensure!(
            words[0] < vocabulary
                && words[2] == u32::MAX
                && words[3] <= u16::MAX as u32
                && words[3] & 0x7f80 != 0x7f80,
            "invalid finite GPU selection"
        );
    } else {
        ensure!(words[2] < vocabulary, "invalid nonfinite GPU position");
    }
    Ok(words)
}

/// The selected row of a record read back after `enqueue`, with `select`'s checks.
pub(super) fn selected_row(words: [u32; 4], vocabulary: u32) -> Result<u32> {
    let words = check_record(words, vocabulary)?;
    ensure!(words[1] == 0, "nonfinite logit at {}", words[2]);
    Ok(words[0])
}

#[cfg(test)]
mod tests {
    use super::{RECORD_BYTES, record_words, selector_layout};

    #[test]
    fn selector_regions_resolve_to_disjoint_planned_ranges() {
        let layout = selector_layout(248_320).unwrap();
        let partials = layout.region("partials").unwrap();
        let result = layout.region("result").unwrap();
        assert_eq!(partials.length, 243 * 16);
        assert_eq!(result.length, RECORD_BYTES as u64);
        assert!(partials.offset + partials.length <= result.offset);
        assert!(result.offset + result.length <= layout.high_water_bytes() as u64);
    }

    #[test]
    fn decodes_the_record_from_a_fixed_readback() {
        let mut bytes = [0_u8; RECORD_BYTES];
        for (word, value) in [7_u32, 0, u32::MAX, 0x3f80].iter().enumerate() {
            bytes[word * 4..word * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(record_words(&bytes), [7, 0, u32::MAX, 0x3f80]);
    }
}
