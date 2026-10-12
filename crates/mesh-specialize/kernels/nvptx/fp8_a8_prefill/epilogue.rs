// SPDX-License-Identifier: Apache-2.0
// NInfer e31bc99b A8 scale/vector epilogue, modified to also store FP32 output.
use core::arch::asm;

pub(super) struct Output {
    pub row_scales: *const f32,
    pub weight_scales: *const u16,
    pub out: *mut u16,
    pub unrounded: *mut f32,
    pub m: u32,
    pub n: u32,
    pub shared: u32,
    pub token_begin: u32,
    pub row_begin: u32,
    pub lane: u32,
    pub warp_token: u32,
    pub warp_row: u32,
}

#[inline(always)]
fn scale(acc: f32, activation: f32, weight: f32) -> f32 {
    let value: f32;
    // SAFETY: Explicit RN preserves (acc * row_scale) * weight_scale order.
    unsafe {
        asm!("mul.rn.f32 {value}, {acc}, {activation};", "mul.rn.f32 {value}, {value}, {weight};",
            value = out(reg32) value, acc = in(reg32) acc,
            activation = in(reg32) activation, weight = in(reg32) weight,
            options(nomem, nostack));
    }
    value
}

impl Output {
    #[inline(always)]
    unsafe fn pair(&self, token_local: u32, column_local: u32, acc: [f32; 2]) {
        let [acc0, acc1] = acc;
        let token = self.token_begin + token_local;
        let column = self.row_begin + column_local;
        let (v0, v1) = if token < self.m {
            // SAFETY: Guarded token and admitted N ensure both scales are in bounds.
            let activation = unsafe { *self.row_scales.add(token as usize) };
            // SAFETY: Paired columns are inside a full N128 tile.
            let w0 = unsafe { *self.weight_scales.add(column as usize) };
            // SAFETY: Paired columns are inside a full N128 tile.
            let w1 = unsafe { *self.weight_scales.add((column + 1) as usize) };
            let v0 = scale(acc0, activation, f32::from_bits(u32::from(w0) << 16));
            let v1 = scale(acc1, activation, f32::from_bits(u32::from(w1) << 16));
            let index = u64::from(token) * u64::from(self.n) + u64::from(column);
            // A null plane means the host has no FP32 reader; BF16 output is unchanged.
            if !self.unrounded.is_null() {
                // SAFETY: Accumulator mapping gives each FP32 output one writer.
                unsafe { self.unrounded.add(index as usize).write(v0); self.unrounded.add((index + 1) as usize).write(v1); }
            }
            (v0, v1)
        } else { (0.0, 0.0) };
        let destination = self.shared + (token_local * 136 + column_local) * 2;
        // SAFETY: Unique BF16 pair in the aliased shared epilogue after all MMA reads.
        unsafe {
            asm!(
                "{{ .reg .b16 h0, h1; .reg .b32 pair;",
                "cvt.rn.bf16.f32 h0, {v0};", "cvt.rn.bf16.f32 h1, {v1};",
                "mov.b32 pair, {{h0, h1}};", "st.shared.b32 [{destination}], pair; }}",
                v0 = in(reg32) v0, v1 = in(reg32) v1,
                destination = in(reg32) destination, options(nostack));
        }
    }

    #[inline(always)]
    pub(super) unsafe fn stage<const TOKEN: u32, const ROW: u32>(&self, acc: [f32; 4]) {
        let [acc0, acc1, acc2, acc3] = acc;
        let token = self.warp_token * 32 + TOKEN * 16 + (self.lane >> 2);
        let column = self.warp_row * 32 + ROW * 8 + 2 * (self.lane & 3);
        // SAFETY: Literal fragment offsets describe disjoint pairs inside the tile.
        unsafe {
            self.pair(token, column, [acc0, acc1]);
            self.pair(token + 8, column, [acc2, acc3]);
        }
    }

    #[inline(always)]
    pub(super) unsafe fn finish(&self, thread: u32) {
        let mut task = thread;
        while task < 1024 {
            let token_local = task / 16;
            let column_local = (task % 16) * 8;
            let token = self.token_begin + token_local;
            if token < self.m {
                let source = self.shared + (token_local * 136 + column_local) * 2;
                let index = u64::from(token) * u64::from(self.n) + u64::from(self.row_begin + column_local);
                // SAFETY: Full 8-element vector, 16-byte aligned globally and in shared.
                let destination = unsafe { self.out.add(index as usize) };
                // SAFETY: CTA barrier precedes reads; every task writes a distinct vector.
                unsafe {
                    asm!(
                        "{{ .reg .b32 v0, v1, v2, v3;",
                        "ld.shared.v4.b32 {{v0, v1, v2, v3}}, [{source}];",
                        "st.global.v4.b32 [{destination}], {{v0, v1, v2, v3}}; }}",
                        source = in(reg32) source, destination = in(reg64) destination,
                        options(nostack));
                }
            }
            task += 256;
        }
    }
}
