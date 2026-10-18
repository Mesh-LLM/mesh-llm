use anyhow::{Context as _, Result, ensure};

#[path = "width.rs"]
mod width;
pub(crate) use width::Width;

#[path = "projected.rs"]
pub(crate) mod projected;

pub(crate) const LAYERS: usize = 48;
pub(crate) const STATE: usize = 48 * 128 * 128 * 4;
pub(crate) const HISTORY: usize = 3 * 20480;
pub(crate) const SIZES: [usize; 10] = [
    STATE, HISTORY, 16384, 16384, 40960, 192, 384, HISTORY, 24576, 49152,
];
pub(crate) const WORDS: [usize; 10] = [4, 2, 4, 4, 2, 2, 4, 2, 2, 4];
pub(crate) const NAMES: [&str; 10] = [
    "S0",
    "H0",
    "Q",
    "K",
    "full_conv",
    "beta",
    "decay",
    "prepared_history",
    "readout_bf16",
    "readout_fp32",
];
pub(crate) const LIMIT: usize = 192 * 1024 * 1024;
pub(crate) const GUARD: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub(crate) start: u64,
    pub(crate) bytes: usize,
}

impl Span {
    pub(crate) fn end(self) -> Result<u64> {
        self.start
            .checked_add(u64::try_from(self.bytes)?)
            .context("capture address overflow")
    }

    pub(crate) fn contains(self, child: Self) -> Result<()> {
        ensure!(
            child.bytes > 0 && child.start >= self.start && child.end()? <= self.end()?,
            "capture source outside owner extent"
        );
        Ok(())
    }

    pub(crate) fn disjoint(self, other: Self) -> Result<()> {
        ensure!(
            self.end()? <= other.start || other.end()? <= self.start,
            "aliased capture ranges"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Layer {
    pub(crate) physical: usize,
    pub(crate) ordinal: usize,
    pub(crate) session: Span,
    pub(crate) history_name: String,
    pub(crate) recurrent_name: String,
    pub(crate) history: Span,
    pub(crate) recurrent: Span,
}

pub(crate) fn mapping(layers: &[Layer], session: Span) -> Result<()> {
    ensure!(
        layers.len() == LAYERS,
        "capture requires exactly 48 GDN layers"
    );
    for (ordinal, layer) in layers.iter().enumerate() {
        let physical = ordinal + ordinal / 3;
        ensure!(
            layer.ordinal == ordinal && layer.physical == physical,
            "missing, duplicate or out-of-order GDN layer {ordinal}"
        );
        ensure!(
            layer.session == session,
            "capture session identity mismatch"
        );
        ensure!(
            layer.history_name == format!("layers.{physical:02}.gdn.history")
                && layer.recurrent_name == format!("layers.{physical:02}.gdn.recurrent"),
            "GDN physical layer/state name mismatch at {physical}"
        );
        ensure!(
            layer.history.bytes == HISTORY && layer.recurrent.bytes == STATE,
            "GDN persistent extent mismatch"
        );
        for span in [layer.history, layer.recurrent] {
            ensure!(
                span.start != 0 && span.start.is_multiple_of(256),
                "unaligned GDN state"
            );
            session.contains(span)?;
            for previous in &layers[..ordinal] {
                span.disjoint(previous.history)?;
                span.disjoint(previous.recurrent)?;
            }
        }
        layer.history.disjoint(layer.recurrent)?;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) struct Layout {
    pub(crate) width: Width,
    pub(crate) offsets: Vec<usize>,
    pub(crate) stride: usize,
    pub(crate) bytes: usize,
}

impl Layout {
    pub(crate) fn new() -> Result<Self> {
        Self::for_width(Width::Two)
    }

    pub(crate) fn for_width(width: Width) -> Result<Self> {
        let mut cursor = 0_usize;
        let mut offsets = vec![0; width.sizes().len()];
        for (offset, &size) in offsets.iter_mut().zip(width.sizes()) {
            *offset = cursor
                .checked_add(GUARD)
                .context("capture guard overflow")?;
            cursor = offset
                .checked_add(size)
                .context("capture extent overflow")?
                .checked_next_multiple_of(GUARD)
                .context("capture alignment overflow")?;
        }
        let stride = cursor
            .checked_add(GUARD)
            .context("capture trailing guard overflow")?;
        let bytes = stride
            .checked_mul(LAYERS)
            .context("capture layer extent overflow")?;
        ensure!(
            bytes + width.poison_bytes() <= LIMIT,
            "capture exceeds 192 MiB"
        );
        Ok(Self {
            width,
            offsets,
            stride,
            bytes,
        })
    }

    pub(crate) fn check_layer(&self, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() == self.stride, "partial capture layer");
        let mut cursor = 0;
        for (index, &size) in self.width.sizes().iter().enumerate() {
            let offset = self.offsets[index];
            ensure!(
                bytes[cursor..offset].iter().all(|&value| value == 255),
                "capture guard/padding changed"
            );
            finite(&bytes[offset..offset + size], self.width.words()[index])
                .with_context(|| format!("capture {}", self.width.names()[index]))?;
            cursor = offset + size;
        }
        ensure!(
            bytes[cursor..].iter().all(|&value| value == 255),
            "capture trailing guard changed"
        );
        Ok(())
    }
}

pub(crate) fn finite(bytes: &[u8], width: usize) -> Result<()> {
    ensure!(
        matches!(width, 2 | 4) && !bytes.is_empty() && bytes.len().is_multiple_of(width),
        "invalid capture float extent"
    );
    for (index, word) in bytes.chunks_exact(width).enumerate() {
        let bits = match width {
            2 => u32::from(u16::from_le_bytes([word[0], word[1]])) << 16,
            4 => u32::from_le_bytes([word[0], word[1], word[2], word[3]]),
            _ => unreachable!(),
        };
        ensure!(
            f32::from_bits(bits).is_finite(),
            "nonfinite or unwritten capture word {index}"
        );
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Pre,
    Projected,
    Inputs,
    Readout,
}

#[derive(Default)]
pub(crate) struct Sequence {
    width: Width,
    next: usize,
}

impl Sequence {
    pub(crate) fn new(width: Width) -> Self {
        Self { width, next: 0 }
    }

    pub(crate) fn accept(&mut self, ordinal: usize, phase: Phase) -> Result<()> {
        let phases = self.width.phases();
        ensure!(
            ordinal < LAYERS
                && ordinal == self.next / phases.len()
                && phases.get(self.next % phases.len()) == Some(&phase),
            "missing, duplicate or out-of-order capture: layer {ordinal}, {phase:?}"
        );
        self.next += 1;
        Ok(())
    }

    pub(crate) fn complete(&self) -> Result<()> {
        ensure!(
            self.next == LAYERS * self.width.phases().len(),
            "incomplete capture: {} of {} boundaries",
            self.next,
            LAYERS * self.width.phases().len()
        );
        Ok(())
    }

    pub(crate) fn ordinal(&self) -> usize {
        (self.next / self.width.phases().len()).min(LAYERS - 1)
    }
}

#[cfg(test)]
#[path = "contract_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "five_tests.rs"]
mod five_tests;
