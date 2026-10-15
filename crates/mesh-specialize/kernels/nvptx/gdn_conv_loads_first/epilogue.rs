use super::super::fp8_a16_decode::{bf16_rn, fma_rn, lane0_load_nc_u16, lane0_load_u16};

pub(super) struct Channel {
    pub(super) taps: *const u16,
    pub(super) history: *mut u16,
    pub(super) channels: usize,
}

pub(super) struct Operands {
    scale: u32,
    history: [u32; 3],
    taps: [u32; 4],
    channel: Channel,
}

impl Operands {
    /// # Safety
    /// Lane 0's scale is readable and immutable. For QKV, all channel taps
    /// are readable/immutable and its three history elements are lane-owned.
    /// Nonzero lanes and Z channels do not dereference convolution pointers.
    #[inline(always)]
    pub(super) unsafe fn load(
        lane: usize,
        scale: *const u16,
        channel: Channel,
        is_z: bool,
    ) -> Self {
        let conv_lane = if is_z { 1 } else { lane };
        // SAFETY: Predicated loads touch only the addresses covered by the contract.
        unsafe {
            Self {
                scale: lane0_load_nc_u16(lane, scale),
                history: [0, 1, 2].map(|tap| {
                    lane0_load_u16(
                        conv_lane,
                        channel.history.wrapping_add(tap * channel.channels),
                    )
                }),
                taps: [0, 1, 2, 3].map(|tap| {
                    lane0_load_nc_u16(
                        conv_lane,
                        channel.taps.wrapping_add(tap * channel.channels),
                    )
                }),
                channel,
            }
        }
    }

    #[inline(always)]
    pub(super) fn scale(&self) -> f32 {
        decode(self.scale)
    }

    /// # Safety
    /// Only lane 0 of a valid QKV channel calls this method; its three
    /// history elements are writable and exclusively owned by that lane.
    #[inline(always)]
    pub(super) unsafe fn finish(&self, projected: f32) -> u16 {
        let mut conv = fma_rn(decode(self.taps[0]), decode(self.history[0]), 0.0);
        conv = fma_rn(decode(self.taps[1]), decode(self.history[1]), conv);
        conv = fma_rn(decode(self.taps[2]), decode(self.history[2]), conv);
        conv = fma_rn(decode(self.taps[3]), projected, conv);
        // Each load zero-extends a u16. Extracting its low bytes is lossless.
        let low_bits = |bits: u32| {
            let bytes = bits.to_le_bytes();
            u16::from_le_bytes([bytes[0], bytes[1]])
        };
        // SAFETY: The caller owns these in-range, aligned history elements.
        unsafe {
            self.channel.history.write(low_bits(self.history[1]));
            self.channel.history.add(self.channel.channels).write(low_bits(self.history[2]));
            self.channel.history.add(2 * self.channel.channels).write(bf16_rn(projected));
        }
        bf16_rn(super::super::silu::silu_ninfer(conv))
    }
}

#[inline(always)]
fn decode(bits: u32) -> f32 {
    f32::from_bits(bits << 16)
}

#[inline(always)]
pub(super) fn mul_rn(left: f32, right: f32) -> f32 {
    let result: f32;
    // SAFETY: Register-only RN multiplication has no memory effects.
    unsafe {
        core::arch::asm!(
            "mul.rn.f32 {result}, {left}, {right};",
            result = out(reg32) result,
            left = in(reg32) left,
            right = in(reg32) right,
            options(pure, nomem, nostack),
        )
    };
    result
}
