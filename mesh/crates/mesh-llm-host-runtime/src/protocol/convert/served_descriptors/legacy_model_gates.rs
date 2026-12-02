//! Translate retired wire gates into generic requirements; relay their opaque bytes.

use crate::mesh::PeerAnnouncement;
#[cfg(test)]
use crate::proto::node::LegacyModelGate;
#[cfg(test)]
use prost::Message;

use mesh_llm_membership::model_descriptors::LEGACY_LIGHTNING_CHANNEL;

#[cfg(test)]
mod tests;

pub(super) fn restore(gates: &[Vec<u8>], ann: &mut PeerAnnouncement) -> Option<()> {
    mesh_llm_membership::model_descriptors::restore_legacy_gates(
        gates,
        &mut ann.served_model_descriptors,
    )
}

pub(in super::super) fn relay(ann: &PeerAnnouncement) -> Vec<Vec<u8>> {
    let mut gates = ann
        .served_model_descriptors
        .iter()
        .flat_map(|descriptor| &descriptor.requires)
        .filter(|requirement| {
            requirement.channel == LEGACY_LIGHTNING_CHANNEL && !requirement.terms.is_empty()
        })
        .map(|requirement| requirement.terms.clone())
        .collect::<Vec<_>>();
    gates.sort();
    gates.dedup();
    gates
}
