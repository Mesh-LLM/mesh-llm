//! Host encoding of 2-D byte tensor maps (`cuTensorMapEncodeTiled`) for TMA kernels.

use super::super::{Context, CuResult, check_cuda, load_symbol};
use anyhow::{Result, ensure};
use std::ffi::{c_uint, c_ulonglong, c_void};

/// `CUtensorMap`: 128 opaque bytes, 64-byte aligned.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(in super::super::super) struct TensorMap(pub(in super::super::super) [u8; 128]);

/// `CUtensorMapSwizzle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super::super) enum Swizzle {
    None = 0,
    Bytes64 = 2,
    Bytes128 = 3,
}

/// `CUtensorMapL2promotion`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super::super) enum Promotion {
    None = 0,
    Bytes128 = 2,
}

/// A row-major `u8` matrix `[rows, columns]` with `row_bytes` between rows, read
/// in `[box_rows, box_columns]` boxes. Out-of-bounds elements read as zero.
#[derive(Clone, Copy, Debug)]
pub(in super::super::super) struct Tiled2d {
    pub(in super::super::super) address: u64,
    pub(in super::super::super) rows: u64,
    pub(in super::super::super) columns: u64,
    pub(in super::super::super) row_bytes: u64,
    pub(in super::super::super) box_rows: u32,
    pub(in super::super::super) box_columns: u32,
    pub(in super::super::super) swizzle: Swizzle,
    pub(in super::super::super) promotion: Promotion,
}

type CuTensorMapEncodeTiledFn = unsafe extern "C" fn(
    *mut TensorMap,
    c_uint,
    c_uint,
    *mut c_void,
    *const c_ulonglong,
    *const c_ulonglong,
    *const c_uint,
    *const c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
) -> CuResult;

const DATA_TYPE_UINT8: c_uint = 0;
const INTERLEAVE_NONE: c_uint = 0;
const OOB_FILL_ZERO: c_uint = 0;

impl Tiled2d {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.address.is_multiple_of(16),
            "tensor map base must be 16-byte aligned"
        );
        ensure!(
            self.row_bytes.is_multiple_of(16) && self.row_bytes >= self.columns,
            "tensor map row stride must be a multiple of 16 covering every column"
        );
        ensure!(
            self.rows > 0 && self.columns > 0,
            "tensor map dimensions must be positive"
        );
        ensure!(
            (1..=256).contains(&self.box_rows) && (1..=256).contains(&self.box_columns),
            "tensor map box dimensions must be in 1..=256"
        );
        ensure!(
            self.box_columns.is_multiple_of(16),
            "tensor map box inner extent must be a multiple of 16 bytes"
        );
        let limit = match self.swizzle {
            Swizzle::None => 256,
            Swizzle::Bytes64 => 64,
            Swizzle::Bytes128 => 128,
        };
        ensure!(
            self.box_columns <= limit,
            "{:?} swizzle needs an inner box of at most {limit} bytes",
            self.swizzle
        );
        Ok(())
    }

    /// Encode this description into a `CUtensorMap`.
    pub(in super::super::super) fn encode(&self, context: &Context) -> Result<TensorMap> {
        self.validate()?;
        let encode: CuTensorMapEncodeTiledFn =
            load_symbol(&context.api._library, b"cuTensorMapEncodeTiled\0")?;
        let dims = [self.columns, self.rows];
        let strides = [self.row_bytes];
        let boxes = [self.box_columns, self.box_rows];
        let element_strides = [1u32, 1];
        let mut map = TensorMap([0; 128]);
        // The driver validates the global address against the current context.
        let _current_context = context.activate()?;
        // SAFETY: `map` is a writable, 64-byte aligned 128-byte `CUtensorMap`; the
        // dimension, stride, box and element-stride arrays hold `rank` (and `rank - 1`
        // for strides) entries and outlive the call. Encoding is host-only and reads
        // no device memory; the address is validated against the driver's alignment
        // rules above and is only dereferenced by later launches.
        let status = unsafe {
            encode(
                &mut map,
                DATA_TYPE_UINT8,
                2,
                self.address as *mut c_void,
                dims.as_ptr(),
                strides.as_ptr(),
                boxes.as_ptr(),
                element_strides.as_ptr(),
                INTERLEAVE_NONE,
                self.swizzle as c_uint,
                self.promotion as c_uint,
                OOB_FILL_ZERO,
            )
        };
        check_cuda(status, "cuTensorMapEncodeTiled")?;
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::{Promotion, Swizzle, TensorMap, Tiled2d};
    use std::mem::{align_of, size_of};

    fn codes() -> Tiled2d {
        Tiled2d {
            address: 0x1000,
            rows: 512,
            columns: 2560,
            row_bytes: 2560,
            box_rows: 256,
            box_columns: 64,
            swizzle: Swizzle::Bytes64,
            promotion: Promotion::Bytes128,
        }
    }

    #[test]
    fn tensor_map_matches_the_driver_abi() {
        assert_eq!(size_of::<TensorMap>(), 128);
        assert_eq!(align_of::<TensorMap>(), 64);
    }

    #[test]
    fn validation_accepts_code_tiles_and_rejects_bad_boxes() {
        assert!(codes().validate().is_ok());
        assert!(
            Tiled2d {
                address: 0x1008,
                ..codes()
            }
            .validate()
            .is_err()
        );
        assert!(
            Tiled2d {
                box_columns: 128,
                ..codes()
            }
            .validate()
            .is_err()
        );
        assert!(
            Tiled2d {
                box_rows: 257,
                ..codes()
            }
            .validate()
            .is_err()
        );
    }
}
