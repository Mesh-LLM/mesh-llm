//! External per-process device-memory high-water samples, shared by both engines.
use super::{model::RequestReceipt, require, write_new};
use crate::command::DynResult;
use serde::{Deserialize, Serialize};
use std::{path::Path, process::Command, sync::mpsc, thread, time::Duration};

const FILE: &str = "peak-memory.json";

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Measurement {
    process_id: u32,
    gpu_uuid: String,
    samples: usize,
    peak_bytes: Option<u64>,
    error: Option<String>,
}

pub(super) fn measure<T>(
    pid: u32,
    gpu: &str,
    output: &Path,
    run: impl FnOnce() -> DynResult<T>,
) -> DynResult<T> {
    let (stop, receiver) = mpsc::channel();
    thread::scope(|scope| {
        let sampler = scope.spawn(move || sample(pid, gpu, &receiver));
        let result = run();
        // Dropping the sender wakes the sampler without waiting out its interval.
        drop(stop);
        let measurement = sampler.join().map_err(|_| "peak memory sampler panicked")?;
        write_new(
            output.join(FILE).to_str().ok_or("non-UTF8 sidecar path")?,
            &measurement,
        )?;
        result
    })
}

fn sample(pid: u32, gpu: &str, stop: &mpsc::Receiver<()>) -> Measurement {
    let mut measurement = Measurement {
        process_id: pid,
        gpu_uuid: gpu.into(),
        samples: 0,
        peak_bytes: None,
        error: None,
    };
    loop {
        match query(pid, gpu) {
            Ok(Some(bytes)) => {
                measurement.samples += 1;
                measurement.peak_bytes = Some(measurement.peak_bytes.unwrap_or(0).max(bytes));
            }
            Ok(None) => {}
            Err(error) => {
                measurement.error = Some(error.to_string());
                break;
            }
        }
        if stop.recv_timeout(Duration::from_millis(10)) != Err(mpsc::RecvTimeoutError::Timeout) {
            break;
        }
    }
    measurement
}

fn query(pid: u32, gpu: &str) -> DynResult<Option<u64>> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
            "-i",
            gpu,
        ])
        .output()?;
    require(output.status.success(), "nvidia-smi memory query failed")?;
    parse_query(std::str::from_utf8(&output.stdout)?, pid)
}

fn parse_query(text: &str, pid: u32) -> DynResult<Option<u64>> {
    let mut peak = None;
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (process, mib) = line.split_once(',').ok_or("invalid memory query row")?;
        if process.trim().parse::<u32>()? == pid {
            let bytes = mib
                .trim()
                .parse::<u64>()?
                .checked_mul(1024 * 1024)
                .ok_or("memory sample overflow")?;
            peak = Some(peak.unwrap_or(0).max(bytes));
        }
    }
    Ok(peak)
}

pub(super) fn import(directory: &Path, pid: u32, receipt: &mut RequestReceipt) -> DynResult<()> {
    let path = directory.join(FILE);
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    if let Some(bytes) = parse_sidecar(&bytes, pid, &receipt.build.gpu_uuid)? {
        receipt.peak_memory_bytes = Some(bytes as f64);
        receipt.peak_memory_method = "actual-device-high-water".into();
    }
    Ok(())
}

fn parse_sidecar(bytes: &[u8], pid: u32, gpu: &str) -> DynResult<Option<u64>> {
    let measurement: Measurement = serde_json::from_slice(bytes)?;
    require(
        measurement.process_id == pid && measurement.gpu_uuid == gpu,
        "peak memory sidecar process/device mismatch",
    )?;
    require(
        (measurement.samples > 0) == measurement.peak_bytes.is_some(),
        "peak memory sidecar sample count mismatch",
    )?;
    Ok(measurement
        .error
        .is_none()
        .then_some(measurement.peak_bytes)
        .flatten())
}

#[cfg(test)]
mod tests;
