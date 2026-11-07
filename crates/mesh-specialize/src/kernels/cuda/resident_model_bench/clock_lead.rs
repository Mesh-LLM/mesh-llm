//! Launch the measurement lead on the forward stream, before any prefill timer.
use super::super::driver::{Context, Module, graph::Stream};
use anyhow::{Result, ensure};
use std::ptr;

/// Admit the lead on every repetition path that applies it: legacy and raw-ID
/// timing, speculation off or MTP. Host-sampled MTP has no lead hook.
pub(super) fn admit(
    speculation: crate::kernels::stream_verify_check::speculation::mode::Mode,
) -> Result<crate::kernels::request_timing::BenchmarkTiming> {
    let timing = super::raw_request::current()?;
    ensure!(
        crate::kernels::bench_clock_lead::current()?.is_none()
            || matches!(
                speculation,
                crate::kernels::stream_verify_check::speculation::mode::Mode::Off
            )
            || crate::kernels::sampling_request::current()?.is_none(),
        "benchmark clock lead does not cover host-sampled speculation"
    );
    Ok(timing)
}

/// The lead duration for one repetition; the warmup (repetition 0) never leads.
pub(super) fn measured(repetition: usize) -> Result<Option<u64>> {
    if repetition == 0 {
        return Ok(None);
    }
    crate::kernels::bench_clock_lead::current()
}

pub(in crate::kernels::cuda) fn launch(
    context: &Context,
    module: &Module<'_>,
    stream: Option<&Stream<'_>>,
    duration_us: u64,
) -> Result<()> {
    let function = module.function("bench_clock_lead_spin")?;
    let grid = [context.benchmark_multiprocessors()?, 1, 1];
    let mut duration_ns = duration_us * 1_000;
    let mut args = [ptr::from_mut(&mut duration_ns).cast()];
    // SAFETY: The kernel takes exactly one u64, copied by the driver during
    // launch. There are no device pointers. Each CTA has 256 threads and no
    // shared memory; the grid has one CTA per device SM.
    unsafe {
        match stream {
            Some(stream) => {
                function.launch_on_stream(stream, grid, [256, 1, 1], 0, &mut args)?;
            }
            None => function.launch(grid, [256, 1, 1], 0, &mut args)?,
        }
    }
    match stream {
        Some(stream) => stream.synchronize(),
        None => context.synchronize(),
    }
}
