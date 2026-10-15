//! Logical byte-address oracle for compact per-KV-head query storage.
use anyhow::{Result, ensure};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub global_element: usize,
    pub shared_byte: usize,
}

/// Independently enumerate logical row/head/channel chunks, not thread scheduling.
pub fn chunks(rows: usize, kv_head: usize) -> Result<Vec<Chunk>> {
    ensure!(
        (2..=8).contains(&rows) && kv_head < 4,
        "invalid query slice"
    );
    let mut result = Vec::with_capacity(rows * 6 * 32);
    for row in 0..rows {
        for query_head in kv_head * 6..(kv_head + 1) * 6 {
            for channel in (0..256).step_by(8) {
                result.push(Chunk {
                    global_element: row * 6144 + query_head * 256 + channel,
                    shared_byte: 49152 + row * 3072 + (query_head % 6) * 512 + channel * 2,
                });
            }
        }
    }
    Ok(result)
}

/// Preserve raw BF16 bits, including signed zero; never decode or requantize Q.
pub fn cache(q: &[u16], rows: usize, kv_head: usize) -> Result<Vec<u16>> {
    ensure!(q.len() == rows * 6144, "Q extent mismatch");
    let mut output = vec![0; rows * 1536];
    for chunk in chunks(rows, kv_head)? {
        let target = (chunk.shared_byte - 49152) / 2;
        output[target..target + 8]
            .copy_from_slice(&q[chunk.global_element..chunk.global_element + 8]);
    }
    Ok(output)
}
