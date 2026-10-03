use super::super::{HIDDEN, Model, VOCABULARY, stem_reference as reference};
use crate::{artifact::schema::DType, packages::qwen3_8_27b::native_mtp_views::Bf16NormView};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(super) struct Source {
    pub gathered: Vec<u16>,
    pub weights: reference::Weights,
    pub parents: Value,
    pub embedding_rows: Vec<Value>,
}

pub(super) fn read(model: &Model<'_, '_>, tokens: &[u32], table: &str) -> Result<Source> {
    ensure!(
        matches!(tokens.len(), 1 | 5),
        "stem source requires T1 or T5"
    );
    let scale_name = format!(
        "{}.weight_scale",
        table
            .strip_suffix(".weight")
            .ok_or_else(|| anyhow::anyhow!("embedding table name lacks .weight"))?
    );
    model.target_owner.tensor(
        table,
        DType::Fp8E4m3,
        &[u64::try_from(VOCABULARY)?, u64::try_from(HIDDEN)?],
        u64::try_from(VOCABULARY * HIDDEN)?,
    )?;
    model.target_owner.tensor(
        &scale_name,
        DType::Bf16,
        &[u64::try_from(VOCABULARY)?, 1],
        u64::try_from(VOCABULARY * 2)?,
    )?;
    let mut gathered = Vec::with_capacity(tokens.len() * HIDDEN);
    let mut embedding_rows = Vec::with_capacity(tokens.len());
    for &token in tokens {
        let row = usize::try_from(token)?;
        ensure!(row < VOCABULARY, "stem embedding token outside vocabulary");
        let mut codes = vec![0; HIDDEN];
        let mut scale = [0; 2];
        model
            .target_owner
            .read_range(table, row * HIDDEN, &mut codes)?;
        model
            .target_owner
            .read_range(&scale_name, row * 2, &mut scale)?;
        let word = u16::from_le_bytes(scale);
        gathered.extend(
            codes
                .iter()
                .map(|&code| crate::fp8_embedding_gather_reference::dequantize(code, word)),
        );
        embedding_rows.push(json!({"token": token, "scale_word": word,
            "codes_sha256": hex::encode(Sha256::digest(&codes))}));
    }
    let norms = &model.native.views().norms;
    let (embedding, embedding_parent) = norm(model, &norms.embedding)?;
    let (hidden, hidden_parent) = norm(model, &norms.hidden)?;
    let (input, input_parent) = norm(model, &norms.input)?;
    Ok(Source {
        gathered,
        weights: reference::Weights {
            embedding,
            hidden,
            input,
        },
        parents: json!([embedding_parent, hidden_parent, input_parent]),
        embedding_rows,
    })
}

fn norm(model: &Model<'_, '_>, view: &Bf16NormView) -> Result<(Vec<u16>, Value)> {
    model.native.norm(view)?;
    ensure!(view.elements == HIDDEN, "stem norm width mismatch");
    let parent = model.native.parent(&view.object_id)?;
    let mut bytes = vec![0; HIDDEN * 2];
    parent.read_range(0, &mut bytes)?;
    let hash = hex::encode(Sha256::digest(&bytes));
    ensure!(
        hash == parent.sha256(),
        "stem norm resident/source parent hash mismatch"
    );
    Ok((
        reference::words(&bytes)?,
        json!({"object_id": parent.object_id(),
        "source_sha256": parent.sha256(), "resident_sha256": hash,
        "source_resident_hash_matches": true}),
    ))
}
