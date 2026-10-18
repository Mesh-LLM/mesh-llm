use crate::admission::hash;
use anyhow::{Result, ensure};
use serde_json::{Value, json};

pub struct Comparison {
    pub name: String,
    pub expected: Vec<u8>,
    pub observed: Vec<u8>,
    pub dims: Vec<usize>,
    pub word: usize,
}

pub fn compare(item: &Comparison) -> Result<Value> {
    ensure!(
        item.expected.len() == item.observed.len(),
        "comparison extent {}",
        item.name
    );
    ensure!(
        item.dims.iter().product::<usize>() * item.word == item.expected.len(),
        "coordinate extent"
    );
    let mismatch = item
        .expected
        .iter()
        .zip(&item.observed)
        .position(|(left, right)| left != right);
    let mut report = json!({"name":item.name,"bytes":item.expected.len(),"words":item.expected.len()/item.word,
        "expected_sha256":hash(&item.expected),"observed_sha256":hash(&item.observed),"dimensions":item.dims,"status":"PASS"});
    if let Some(offset) = mismatch {
        let index = offset / item.word;
        let mut remaining = index;
        let mut coordinates = vec![0; item.dims.len()];
        for axis in (0..item.dims.len()).rev() {
            coordinates[axis] = remaining % item.dims[axis];
            remaining /= item.dims[axis];
        }
        let start = index.saturating_sub(2);
        let end = (index + 3).min(item.expected.len() / item.word);
        let mut neighbors = vec![];
        for position in start..end {
            let range = position * item.word..(position + 1) * item.word;
            let expected = &item.expected[range.clone()];
            let observed = &item.observed[range];
            let bits = |bytes: &[u8]| -> Result<u32> {
                Ok(match item.word {
                    2 => u32::from(u16::from_le_bytes(bytes.try_into()?)),
                    4 => u32::from_le_bytes(bytes.try_into()?),
                    _ => unreachable!(),
                })
            };
            let left = bits(expected)?;
            let right = bits(observed)?;
            let value = |bits| match item.word {
                2 => f32::from_bits(bits << 16),
                4 => f32::from_bits(bits),
                _ => unreachable!(),
            };
            neighbors.push(json!({"flat":position,"expected_bits":format!("{left:08x}"),"observed_bits":format!("{right:08x}"),"expected_value":value(left),"observed_value":value(right)}));
        }
        report["status"] = json!("FAIL");
        report["first_mismatch"] = json!({"byte_offset":offset,"word_offset":index,"coordinates":coordinates,"neighbors":neighbors});
    }
    Ok(report)
}
