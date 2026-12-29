//! Join the console inventory with the model IDs served over HTTP.

use crate::mesh::MeshCatalogEntry;
use crate::mesh::peer_models::{advertised_model_for_runtime, runtime_names};
use crate::proto::node::CompactModelMetadata;
use crate::runtime_data::ModelViewInput;
use mesh_llm_types::mesh::model_names::quant_alias;
use std::collections::{HashMap, HashSet};

pub(super) fn entries(
    input: &mut ModelViewInput,
    metadata: &mut HashMap<String, CompactModelMetadata>,
    sizes: &mut HashMap<String, u64>,
) -> Vec<MeshCatalogEntry> {
    let served: HashSet<_> = input.served_models.iter().map(String::as_str).collect();
    let mut aliases = HashSet::new();
    let mut descriptors = HashMap::new();
    for peer in &input.peers {
        // Two peers can use the same runtime quant for different files.
        // Translate each peer's inventory before combining their metadata.
        let mut files = HashMap::new();
        if peer.accepts_http_inference() {
            for runtime in runtime_names(peer) {
                if served.contains(runtime.as_str()) {
                    continue;
                }
                if let Some((file, descriptor)) = advertised_model_for_runtime(peer, runtime)
                    && served.contains(file.as_str())
                    && quant_alias(&file).as_ref() == Some(runtime)
                {
                    aliases.insert(runtime.as_str());
                    descriptors.entry(file.clone()).or_insert(descriptor);
                    files.insert(runtime.as_str(), file);
                }
            }
        }
        for meta in &peer.available_model_metadata {
            let key = files
                .get(meta.model_key.as_str())
                .unwrap_or(&meta.model_key);
            metadata.entry(key.clone()).or_insert_with(|| meta.clone());
        }
        for (name, size) in &peer.available_model_sizes {
            let key = files.get(name.as_str()).unwrap_or(name);
            sizes.entry(key.clone()).or_insert(*size);
        }
    }

    let mut catalog = std::mem::take(&mut input.catalog);
    catalog.retain(|entry| !aliases.contains(entry.model_name.as_str()));
    let mut names: HashSet<_> = catalog
        .iter()
        .map(|entry| entry.model_name.clone())
        .collect();
    for name in input.served_models.iter().chain(&input.my_hosted_models) {
        if !name.trim().is_empty() && names.insert(name.clone()) {
            catalog.push(MeshCatalogEntry {
                model_name: name.clone(),
                descriptor: descriptors.get(name).copied().cloned(),
            });
        }
    }
    catalog
}
