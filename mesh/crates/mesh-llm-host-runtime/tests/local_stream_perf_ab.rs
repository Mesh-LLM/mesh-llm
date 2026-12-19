//! Interleaved A/B latency, throughput, and heap-allocation benchmark for
//! `--experimental-streaming` (`LocalStreamMode::Legacy` vs `ExperimentalStreaming`).
//!
//! Uses a single shared `mesh::Node` toggling `LocalStreamMode` between
//! interleaved pairs and a binary-local `#[global_allocator]` (`CountingAllocator`)
//! tracking monotonic per-window `ALLOC_BYTES` (immune to pre-window background
//! frees) alongside signed process-global `LIVE_BYTES` (reported as net process
//! live-byte high-water delta).

use mesh_llm_host_runtime::__local_stream_bench::{
    LocalStreamBenchHarness, LocalStreamBenchSample,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering, fence};
use std::time::Duration;

struct CountingAllocator;

static MEASURING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static WINDOW_BASELINE: AtomicIsize = AtomicIsize::new(0);
static PEAK_LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

fn record_alloc(size: usize) {
    let delta = size as isize;
    let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
    if MEASURING.load(Ordering::Acquire) {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        ALLOC_BYTES.fetch_add(size as u64, Ordering::Relaxed);
        PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed);
    }
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            let delta = new_size as isize - layout.size() as isize;
            let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
            if MEASURING.load(Ordering::Acquire) {
                let growth = new_size.saturating_sub(layout.size());
                if growth > 0 {
                    ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                    ALLOC_BYTES.fetch_add(growth as u64, Ordering::Relaxed);
                }
                PEAK_LIVE_BYTES.fetch_max(live, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

struct MemRoundSample {
    alloc_count: u64,
    alloc_bytes: u64,
    /// Net process live-byte high-water delta over the measurement window.
    /// Background Tokio/iroh tasks freeing pre-window allocations can dip
    /// `LIVE_BYTES` below baseline; pair with monotonic `alloc_bytes` above.
    net_peak_live_delta_bytes: u64,
}

fn begin_mem_window() {
    ALLOC_COUNT.store(0, Ordering::Release);
    ALLOC_BYTES.store(0, Ordering::Release);
    let baseline = LIVE_BYTES.load(Ordering::Relaxed);
    WINDOW_BASELINE.store(baseline, Ordering::Release);
    PEAK_LIVE_BYTES.store(baseline, Ordering::Release);
    fence(Ordering::SeqCst);
    MEASURING.store(true, Ordering::Release);
}

fn end_mem_window() -> MemRoundSample {
    MEASURING.store(false, Ordering::Release);
    fence(Ordering::SeqCst);
    let baseline = WINDOW_BASELINE.load(Ordering::Acquire);
    let peak = PEAK_LIVE_BYTES.load(Ordering::Acquire);
    MemRoundSample {
        alloc_count: ALLOC_COUNT.load(Ordering::Acquire),
        alloc_bytes: ALLOC_BYTES.load(Ordering::Acquire),
        net_peak_live_delta_bytes: (peak - baseline).max(0) as u64,
    }
}

#[derive(Default)]
struct ArmSamples {
    ttft_us: Vec<u64>,
    inter_chunk_us: Vec<u64>,
    total_us: Vec<u64>,
    chunk_count: u64,
    wall_secs: f64,
    req_count: u64,
    alloc_count: u64,
    alloc_bytes: u64,
    peak_live_delta_bytes: Vec<u64>,
}

impl ArmSamples {
    fn record_round(
        &mut self,
        samples: Vec<LocalStreamBenchSample>,
        wall_secs: f64,
        mem: MemRoundSample,
    ) {
        self.wall_secs += wall_secs;
        self.req_count += samples.len() as u64;
        self.alloc_count += mem.alloc_count;
        self.alloc_bytes += mem.alloc_bytes;
        self.peak_live_delta_bytes
            .push(mem.net_peak_live_delta_bytes);
        for sample in samples {
            if let Some(ttft) = sample.ttft_us {
                self.ttft_us.push(ttft);
            }
            self.inter_chunk_us.extend(sample.inter_chunk_us);
            self.total_us.push(sample.total_us);
            self.chunk_count += sample.chunk_count;
        }
    }
}

fn percentile(values: &mut [u64], pct: f64) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let idx = (((values.len() - 1) as f64) * (pct / 100.0)).round() as usize;
    values[idx.min(values.len() - 1)]
}

fn pct_delta(a: f64, b: f64) -> String {
    if a == 0.0 {
        return "n/a".to_owned();
    }
    format!("{:+.1}%", ((b - a) / a) * 100.0)
}

fn print_scenario_report(
    label: &str,
    pressure_updates: Option<u64>,
    arm_a: &mut ArmSamples,
    arm_b: &mut ArmSamples,
) {
    let tput_a = arm_a.chunk_count as f64 / arm_a.wall_secs.max(f64::EPSILON);
    let tput_b = arm_b.chunk_count as f64 / arm_b.wall_secs.max(f64::EPSILON);
    match pressure_updates {
        Some(updates) => {
            println!("\n=== Local Streaming A/B ({label}, pressure_updates={updates}) ===");
        }
        None => println!("\n=== Local Streaming A/B ({label}) ==="),
    }
    println!(
        "{:<22} {:>12} {:>12} {:>10}",
        "Metric", "Legacy (A)", "Stream (B)", "Delta"
    );
    for (metric, a, b) in [
        (
            "TTFT p50 (us)",
            percentile(&mut arm_a.ttft_us, 50.0),
            percentile(&mut arm_b.ttft_us, 50.0),
        ),
        (
            "TTFT p95 (us)",
            percentile(&mut arm_a.ttft_us, 95.0),
            percentile(&mut arm_b.ttft_us, 95.0),
        ),
        (
            "TTFT p99 (us)",
            percentile(&mut arm_a.ttft_us, 99.0),
            percentile(&mut arm_b.ttft_us, 99.0),
        ),
        (
            "Chunk p50 (us)",
            percentile(&mut arm_a.inter_chunk_us, 50.0),
            percentile(&mut arm_b.inter_chunk_us, 50.0),
        ),
        (
            "Chunk p95 (us)",
            percentile(&mut arm_a.inter_chunk_us, 95.0),
            percentile(&mut arm_b.inter_chunk_us, 95.0),
        ),
        (
            "Chunk p99 (us)",
            percentile(&mut arm_a.inter_chunk_us, 99.0),
            percentile(&mut arm_b.inter_chunk_us, 99.0),
        ),
        (
            "Total p50 (us)",
            percentile(&mut arm_a.total_us, 50.0),
            percentile(&mut arm_b.total_us, 50.0),
        ),
        (
            "Total p95 (us)",
            percentile(&mut arm_a.total_us, 95.0),
            percentile(&mut arm_b.total_us, 95.0),
        ),
    ] {
        println!(
            "{:<22} {:>12} {:>12} {:>10}",
            metric,
            a,
            b,
            pct_delta(a as f64, b as f64)
        );
    }
    println!(
        "{:<22} {:>12.1} {:>12.1} {:>10}",
        "Chunks/sec",
        tput_a,
        tput_b,
        pct_delta(tput_a, tput_b)
    );
    let allocs_a = arm_a.alloc_count as f64 / arm_a.req_count.max(1) as f64;
    let allocs_b = arm_b.alloc_count as f64 / arm_b.req_count.max(1) as f64;
    let alloc_kib_a = arm_a.alloc_bytes as f64 / arm_a.req_count.max(1) as f64 / 1024.0;
    let alloc_kib_b = arm_b.alloc_bytes as f64 / arm_b.req_count.max(1) as f64 / 1024.0;
    let peak_p50_kib_a = percentile(&mut arm_a.peak_live_delta_bytes, 50.0) as f64 / 1024.0;
    let peak_p50_kib_b = percentile(&mut arm_b.peak_live_delta_bytes, 50.0) as f64 / 1024.0;
    let peak_max_kib_a = arm_a
        .peak_live_delta_bytes
        .iter()
        .copied()
        .max()
        .unwrap_or(0) as f64
        / 1024.0;
    let peak_max_kib_b = arm_b
        .peak_live_delta_bytes
        .iter()
        .copied()
        .max()
        .unwrap_or(0) as f64
        / 1024.0;
    for (metric, a, b) in [
        ("Allocs/req", allocs_a, allocs_b),
        ("Alloc KiB/req", alloc_kib_a, alloc_kib_b),
        ("Net peak d-p50 KiB", peak_p50_kib_a, peak_p50_kib_b),
        ("Net peak d-max KiB", peak_max_kib_a, peak_max_kib_b),
    ] {
        println!(
            "{:<22} {:>12.1} {:>12.1} {:>10}",
            metric,
            a,
            b,
            pct_delta(a, b)
        );
    }
}

async fn run_measured_arm(
    harness: &LocalStreamBenchHarness,
    raw_request: &[u8],
    concurrency: usize,
    experimental: bool,
    target: &mut ArmSamples,
) {
    harness.set_experimental(experimental);
    tokio::task::yield_now().await;
    begin_mem_window();
    let (samples, secs) = harness.run_round(raw_request, concurrency).await;
    target.record_round(samples, secs, end_mem_window());
}

async fn run_scenario(
    label: &str,
    concurrency: usize,
    chunks: usize,
    delay_us: u64,
    pressure_lanes: Option<usize>,
) {
    let delay = Duration::from_micros(delay_us);
    let harness = LocalStreamBenchHarness::new(chunks, delay, pressure_lanes).await;
    let raw_request = harness.make_chat_request();

    const WARMUP_PAIRS: usize = 4;
    const MEASURED_PAIRS: usize = 20;

    for _ in 0..WARMUP_PAIRS {
        harness.set_experimental(false);
        let _ = harness.run_round(&raw_request, concurrency).await;
        harness.set_experimental(true);
        let _ = harness.run_round(&raw_request, concurrency).await;
    }

    let mut arm_a = ArmSamples::default();
    let mut arm_b = ArmSamples::default();
    for pair in 0..MEASURED_PAIRS {
        if pair % 2 == 0 {
            run_measured_arm(&harness, &raw_request, concurrency, false, &mut arm_a).await;
            run_measured_arm(&harness, &raw_request, concurrency, true, &mut arm_b).await;
        } else {
            run_measured_arm(&harness, &raw_request, concurrency, true, &mut arm_b).await;
            run_measured_arm(&harness, &raw_request, concurrency, false, &mut arm_a).await;
        }
    }

    let pressure_updates = pressure_lanes.map(|_| {
        let updates = harness.pressure_updates_observed();
        assert!(
            updates > 0,
            "LocalStreamLink pressure subscriber must observe updates during benchmark"
        );
        updates
    });
    print_scenario_report(label, pressure_updates, &mut arm_a, &mut arm_b);
    harness.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn local_stream_perf_ab() {
    for (label, concurrency, chunks, delay_us, pressure_lanes) in [
        ("C=1, chunks=64, 0us", 1, 64, 0, None),
        ("C=8, chunks=64, 0us", 8, 64, 0, None),
        ("C=8, chunks=64, 500us/tok", 8, 64, 500, None),
        (
            "C=8, chunks=64, 0us + LocalStreamLink(4)",
            8,
            64,
            0,
            Some(4),
        ),
    ] {
        run_scenario(label, concurrency, chunks, delay_us, pressure_lanes).await;
    }
}
