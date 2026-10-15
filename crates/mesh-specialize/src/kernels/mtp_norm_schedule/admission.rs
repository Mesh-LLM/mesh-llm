use super::{Kernel, RawOutput};
use std::fmt;

/// Untrusted host scalars, checked before any operation-owned allocation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub(crate) rows: usize,
    pub(crate) width: usize,
    pub(crate) epsilon: f32,
}

/// Six device addresses in the existing ABI's order; no host pointers are created.
/// Addresses do not prove allocation extents, initialized data, aliasing or lifetime.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Operands {
    Embedding {
        table: u64,
        tokens: u64,
        weight: u64,
        residual: u64,
        normalized: u64,
        unrounded: u64,
    },
    Residual {
        residual: u64,
        branch: u64,
        weight: u64,
        sum: u64,
        normalized: u64,
        unrounded: u64,
    },
}

/// Scalar-admitted plan; operand admission is still required before allocation/enqueue.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Parameters {
    kernel: Kernel,
    shape: Shape,
}

/// Fully host-admitted launch metadata, not a CUDA safety or arithmetic certificate.
/// Parent must retain owners, check extents/tokens/finite data/aliases and ordering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Launch {
    entry: &'static str,
    grid: [u32; 3],
    block: [u32; 3],
    pointers: [u64; 6],
    width: u32,
    epsilon: f32,
    raw_output: RawOutput,
}

/// Admission failures only; device qualification remains outside this contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Error {
    UnknownSelection,
    NonUnicodeSelection,
    Rows,
    Width {
        kernel: Kernel,
    },
    Epsilon,
    Address {
        operand: &'static str,
        alignment: u64,
    },
    AddressOverflow {
        operand: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownSelection => write!(formatter, "{} must be legacy or v2", super::ENV),
            Self::NonUnicodeSelection => write!(formatter, "{} must be Unicode", super::ENV),
            Self::Rows => formatter.write_str("MTP norm requires 1..=2048 rows"),
            Self::Width { kernel } => write!(formatter, "invalid MTP norm width for {kernel:?}"),
            Self::Epsilon => formatter.write_str("MTP norm epsilon must be positive and finite"),
            Self::Address { operand, alignment } => write!(
                formatter,
                "{operand} must be nonzero and {alignment}-byte aligned"
            ),
            Self::AddressOverflow { operand } => {
                write!(formatter, "{operand} address range overflows u64")
            }
        }
    }
}

impl std::error::Error for Error {}

impl Parameters {
    /// Check scalar limits only; operand addresses and GPU behavior remain unqualified.
    ///
    /// # Errors
    /// Rejects invalid rows, width or epsilon before any allocation or enqueue.
    pub(super) fn new(kernel: Kernel, shape: Shape) -> Result<Self, Error> {
        if !(1..=2048).contains(&shape.rows) {
            return Err(Error::Rows);
        }
        let valid_width = match kernel {
            Kernel::Legacy => (1..=32768).contains(&shape.width),
            Kernel::V2 => (2..=6144).contains(&shape.width) && shape.width.is_multiple_of(2),
        };
        if !valid_width {
            return Err(Error::Width { kernel });
        }
        if !shape.epsilon.is_finite() || shape.epsilon <= 0.0 {
            return Err(Error::Epsilon);
        }
        Ok(Self { kernel, shape })
    }

    /// Admit every dereferenced address before operation-owned allocation or enqueue.
    /// Use already-owned output storage; this cannot check future allocation addresses.
    /// Checks minimum address spans, not actual extents, token IDs, aliasing or GPU safety.
    ///
    /// # Errors
    /// Rejects null, misaligned or overflowing dereferenced address spans.
    pub(crate) fn launch(self, operands: Operands) -> Result<Launch, Error> {
        let row_bytes = u64::try_from(self.shape.width).map_err(|_| Error::Width {
            kernel: self.kernel,
        })? * 2;
        let matrix_bytes = row_bytes * u64::try_from(self.shape.rows).map_err(|_| Error::Rows)?;
        let (entry, pointers, names, spans) = match operands {
            Operands::Embedding {
                table,
                tokens,
                weight,
                residual,
                normalized,
                unrounded,
            } => (
                self.kernel.embedding_symbol(),
                [table, tokens, weight, residual, normalized, unrounded],
                [
                    "table",
                    "tokens",
                    "weight",
                    "residual",
                    "normalized",
                    "unrounded",
                ],
                [
                    row_bytes,
                    u64::try_from(self.shape.rows).map_err(|_| Error::Rows)? * 4,
                    row_bytes,
                    matrix_bytes,
                    matrix_bytes,
                    matrix_bytes * 2,
                ],
            ),
            Operands::Residual {
                residual,
                branch,
                weight,
                sum,
                normalized,
                unrounded,
            } => (
                self.kernel.residual_symbol(),
                [residual, branch, weight, sum, normalized, unrounded],
                [
                    "residual",
                    "branch",
                    "weight",
                    "sum",
                    "normalized",
                    "unrounded",
                ],
                [
                    matrix_bytes,
                    matrix_bytes,
                    row_bytes,
                    matrix_bytes,
                    matrix_bytes,
                    matrix_bytes * 2,
                ],
            ),
        };
        for (index, ((address, operand), bytes)) in
            pointers.iter().zip(names).zip(spans).enumerate()
        {
            let alignment = match (self.kernel, operands, index) {
                (Kernel::V2, _, 5) => continue,
                (_, Operands::Embedding { .. }, 1) | (_, _, 5) => 4,
                (Kernel::Legacy, _, _) => 2,
                (Kernel::V2, _, _) => 4,
            };
            if *address == 0 || !address.is_multiple_of(alignment) {
                return Err(Error::Address { operand, alignment });
            }
            address
                .checked_add(bytes)
                .ok_or(Error::AddressOverflow { operand })?;
        }
        Ok(Launch {
            entry,
            grid: [
                u32::try_from(self.shape.rows).map_err(|_| Error::Rows)?,
                1,
                1,
            ],
            block: [self.kernel.threads(), 1, 1],
            pointers,
            width: u32::try_from(self.shape.width).map_err(|_| Error::Width {
                kernel: self.kernel,
            })?,
            epsilon: self.shape.epsilon,
            raw_output: self.kernel.raw_output(),
        })
    }
}

impl Launch {
    /// Existing entry name, not evidence that CUDA resolved or executed it.
    pub(crate) const fn entry(self) -> &'static str {
        self.entry
    }
    /// One CTA per row; execution and row data remain unqualified.
    pub(crate) const fn grid(self) -> [u32; 3] {
        self.grid
    }
    /// Required thread geometry, not GPU qualification.
    pub(crate) const fn block(self) -> [u32; 3] {
        self.block
    }
    /// Original six-pointer ABI order; ownership and alias safety remain parent obligations.
    pub(crate) const fn pointers(self) -> [u64; 6] {
        self.pointers
    }
    /// Admitted scalar width; allocation extents remain unqualified.
    pub(crate) const fn width(self) -> u32 {
        self.width
    }
    /// Positive finite epsilon; input finiteness and arithmetic remain unqualified.
    pub(crate) const fn epsilon(self) -> f32 {
        self.epsilon
    }
    /// V2's raw slot is ignored, never qualified as written.
    pub(crate) const fn raw_output(self) -> RawOutput {
        self.raw_output
    }
}
