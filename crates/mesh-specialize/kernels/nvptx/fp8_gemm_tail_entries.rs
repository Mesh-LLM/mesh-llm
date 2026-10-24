//! Exact flat CUDA ABI shared by the single and paired tail launchers.
use super::gemm_tail::{Input, Matrix, Plan};
use super::ptx;

macro_rules! entry {
    ($name:ident, $reduce:literal) => {
        /// Final-wave GEMM or reduction entry. FP32 sums precede scaling/BF16 rounding.
        /// # Safety
        /// SM120a; partial: 256 threads, 99392 dynamic shared, grid full+partials.
        /// Reduce: 256 threads, no shared, grid tail*32. Matrices use full N256/K128
        /// tiles; maps have boxes [128,128]/[128,256]. Workspace is partials*32768
        /// FP32. Outputs cover m*n, optional raw planes cover m*n FP32. Inputs,
        /// outputs, maps, and workspace are disjoint and live through completion.
        /// A zero n1 selects a single matrix. All dimensions and indices fit u32.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            scales: *const f32, m: u32, k: u32, map: *const u8,
            ws0: *const u16, out0: *mut u16, raw0: *mut f32, n0: u32, map0: *const u8,
            ws1: *const u16, out1: *mut u16, raw1: *mut f32, n1: u32, map1: *const u8,
            workspace: *mut f32, full: u32, tail: u32, partials: u32,
        ) {
            let [_, block, ..] = ptx::coordinates();
            if m == 0 || k == 0 || k % 128 != 0 || n0 % 256 != 0 || n1 % 256 != 0
                || tail == 0 || partials < tail * 2 { return; }
            let input = Input { scales, m, k, map };
            let matrices = [Matrix { scales: ws0, out: out0, raw: raw0, n: n0, map: map0 },
                Matrix { scales: ws1, out: out1, raw: raw1, n: n1, map: map1 }];
            let plan = Plan { full, tail, partials };
            if $reduce {
                if block >= tail * 32 { return; }
                // SAFETY: Flat entry contract supplies live buffers and completed partials.
                unsafe { super::gemm_tail::reduce(input, matrices, (workspace, plan)) };
            } else {
                if block >= full + partials { return; }
                // SAFETY: Uniform valid block, full tile maps, and caller-sized workspace.
                unsafe { super::gemm_tail::run(input, matrices, (workspace, plan)) };
            }
        }
    };
}
entry!(fp8_gemm_tail_partial, false);
entry!(fp8_gemm_tail_reduce, true);
