//! Scoped eager diagnostic host I/O only; never queries or synchronizes CUDA.
use anyhow::{Context as _, Result, ensure};
use std::{
    cell::RefCell, fs::OpenOptions, io::Write, marker::PhantomData, path::Path, rc::Rc,
    time::Instant,
};
const ENV: &str = "MESH_SPECIALIZE_PENDING_HOST_TRACE";
struct Writer {
    output: Box<dyn Write>,
    start: Instant,
    seq: u64,
}
thread_local! { static ACTIVE: RefCell<Option<Writer>> = const { RefCell::new(None) }; }
pub(in super::super) struct Scope {
    _thread: PhantomData<Rc<()>>,
}
impl Scope {
    pub(in super::super) fn from_env() -> Result<Option<Self>> {
        let path = match std::env::var(ENV) {
            Ok(path) => path,
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        ensure!(
            Path::new(&path).is_absolute(),
            "{ENV} requires an absolute file path"
        );
        ACTIVE.with_borrow(|active| {
            ensure!(active.is_none(), "nested pending host trace");
            Ok(())
        })?;
        let file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .with_context(|| format!("open {ENV}={path}"))?;
        Self::install(Box::new(file)).map(Some)
    }
    fn install(output: Box<dyn Write>) -> Result<Self> {
        ACTIVE.with_borrow_mut(|active| {
            ensure!(active.is_none(), "nested pending host trace");
            *active = Some(Writer {
                output,
                start: Instant::now(),
                seq: 0,
            });
            Ok(Self {
                _thread: PhantomData,
            })
        })
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|active| {
            active.take();
        });
    }
}
fn marker(
    stage: &str,
    kernel: Option<&str>,
    grid: Option<[u32; 3]>,
    rows: Option<usize>,
    begin: Option<(u64, f64)>,
    ok: Option<bool>,
    error: Option<&str>,
) -> Result<(u64, f64)> {
    ACTIVE.with_borrow_mut(|active| {
        let writer = active.as_mut().context("pending host trace owner missing")?;
        let elapsed = writer.start.elapsed().as_secs_f64();
        let seq = writer.seq.checked_add(1).context("pending host trace sequence overflow")?;
        let (call, started) = begin.unwrap_or((seq, elapsed));
        let value = serde_json::json!({"seq":seq,"call":call,"stage":stage,"kernel":kernel,"grid":grid,"rows":rows,
            "event":if begin.is_some() {"return"} else {"begin"},"elapsed_begin":started,
            "elapsed_return":begin.map(|_| elapsed),"ok":ok,"error":error});
        let mut bytes = serde_json::to_vec(&value)?; bytes.push(b'\n');
        writer.output.write_all(&bytes).context("write pending host trace marker")?;
        writer.seq = seq;
        Ok((call, started))
    })
}
pub(in super::super) fn call<T>(
    stage: &str,
    kernel: Option<&str>,
    grid: Option<[u32; 3]>,
    rows: Option<usize>,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if !ACTIVE.with_borrow(|active| active.is_some()) {
        return operation();
    }
    let begin = marker(stage, kernel, grid, rows, None, None, None)?;
    let result = operation();
    let error = result.as_ref().err().map(|error| format!("{error:#}"));
    let written = marker(
        stage,
        kernel,
        grid,
        rows,
        Some(begin),
        Some(result.is_ok()),
        error.as_deref(),
    );
    match (result, written) {
        (Ok(value), Ok(_)) => Ok(value),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Ok(_)) => Err(error),
        (Err(error), Err(trace)) => {
            Err(error.context(format!("pending host trace also failed: {trace:#}")))
        }
    }
}
#[cfg(test)]
#[path = "driver_pending_host_trace_tests.rs"]
mod tests;
