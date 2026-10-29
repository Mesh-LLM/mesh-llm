//! Deterministic case expansion, partitioned by process-fixed configuration.
use super::{BoundaryCheckRequest, Failure, Graph, Kv, Path};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub prompt_tokens: usize,
    pub chunk_rows: usize,
    pub capacity: usize,
    pub output_tokens: usize,
    pub path: Path,
    pub depth: usize,
    pub graph: Graph,
    pub kv: Kv,
    #[serde(default)]
    pub stop_tokens: Vec<u32>,
    #[serde(default)]
    pub failure: Failure,
}

impl Case {
    pub fn bind(&self, tokens: &[u32]) -> Result<BoundaryCheckRequest> {
        ensure!(
            self.prompt_tokens > 0 && self.prompt_tokens <= tokens.len(),
            "frozen token corpus is too short"
        );
        let request = BoundaryCheckRequest {
            tokens: tokens[..self.prompt_tokens].to_vec(),
            chunk_rows: self.chunk_rows,
            capacity: self.capacity,
            output_tokens: self.output_tokens,
            path: self.path,
            depth: self.depth,
            graph: self.graph,
            kv: self.kv,
            stop_tokens: self.stop_tokens.clone(),
            failure: self.failure,
        };
        request.validate()?;
        Ok(request)
    }
}

/// Required boundary lengths and all actual placement paths for one process.
pub fn qualification(kv: Kv, graph: Graph) -> Vec<Case> {
    let mut cases = Vec::new();
    for path in [
        Path::Fresh,
        Path::Retained,
        Path::Fused,
        Path::RetainedFused,
    ] {
        for prompt_tokens in [1, 2047, 2048, 2049, 4096, 8192, 32767] {
            for depth in [1, 4] {
                cases.push(Case {
                    prompt_tokens,
                    chunk_rows: 2048,
                    capacity: 40960,
                    output_tokens: if prompt_tokens >= 8192 { 256 } else { 16 },
                    path,
                    depth,
                    graph,
                    kv,
                    stop_tokens: Vec::new(),
                    failure: Failure::None,
                });
            }
        }
    }
    cases
}

/// Bounded Phase-B positive matrix. Fault/capacity cases are explicit input cases.
pub fn phase_b(kv: Kv, graph: Graph, chunk_rows: usize) -> Result<Vec<Case>> {
    ensure!(
        matches!(chunk_rows, 512 | 2048),
        "unsupported chunk partition"
    );
    let mut cases = Vec::new();
    for path in [
        Path::Fresh,
        Path::Retained,
        Path::Fused,
        Path::RetainedFused,
    ] {
        for prompt_tokens in [chunk_rows - 1, chunk_rows, chunk_rows + 1] {
            cases.push(Case {
                prompt_tokens,
                chunk_rows,
                capacity: 40960,
                output_tokens: 16,
                path,
                depth: 4,
                graph,
                kv,
                stop_tokens: Vec::new(),
                failure: Failure::None,
            });
        }
    }
    if chunk_rows == 2048 {
        for path in [
            Path::Fresh,
            Path::Retained,
            Path::Fused,
            Path::RetainedFused,
        ] {
            cases.push(Case {
                prompt_tokens: 2049,
                chunk_rows,
                capacity: 40960,
                output_tokens: 16,
                path,
                depth: 1,
                graph,
                kv,
                stop_tokens: Vec::new(),
                failure: Failure::None,
            });
        }
        if graph == Graph::Auto {
            for path in [Path::Fresh, Path::RetainedFused] {
                cases.push(Case {
                    prompt_tokens: 32767,
                    chunk_rows,
                    capacity: 40960,
                    output_tokens: 256,
                    path,
                    depth: 4,
                    graph,
                    kv,
                    stop_tokens: Vec::new(),
                    failure: Failure::None,
                });
            }
        }
    }
    Ok(cases)
}
