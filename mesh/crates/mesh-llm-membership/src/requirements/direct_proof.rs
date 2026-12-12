//! A live endpoint proves its mesh, policy and release attestation together.

use super::*;

fn direct_admission_attestation_hash(
    release_attestation: Option<&ReleaseBuildAttestation>,
) -> String {
    release_attestation
        .map(|attestation| {
            attestation
                .canonical_hash_hex()
                .unwrap_or_else(|_| "invalid-release-attestation".to_string())
        })
        .unwrap_or_else(|| "missing-release-attestation".to_string())
}
impl DirectNodeAdmissionProof {
    pub fn sign_for_endpoint(
        key: &iroh::SecretKey,
        mesh_id: &str,
        policy_hash: &str,
        attestation: Option<&ReleaseBuildAttestation>,
    ) -> Result<Self, MeshRequirementRejectReason> {
        let mut proof = Self {
            version: DIRECT_NODE_ADMISSION_PROOF_VERSION,
            sender_id: key.public().as_bytes().to_vec(),
            mesh_id: mesh_id.into(),
            policy_hash: policy_hash.into(),
            attestation_hash: direct_admission_attestation_hash(attestation),
            timestamp_unix_ms: current_time_unix_ms(),
            signature_algorithm: ED25519_SIGNATURE_ALGORITHM.into(),
            signature: Vec::new(),
        };
        proof.signature = key.sign(&proof.canonical_bytes()?).to_bytes().to_vec();
        Ok(proof)
    }

    pub fn verify_membership(
        &self,
        peer: iroh::EndpointId,
        mesh_id: &str,
        policy_hash: &str,
        announced_mesh: Option<&str>,
        announced_policy: Option<&str>,
        attestation: Option<&ReleaseBuildAttestation>,
    ) -> Result<(), MeshRequirementRejectReason> {
        self.verify_for_live_sender(peer.as_bytes(), current_time_unix_ms())?;
        if self.mesh_id.trim() != mesh_id
            || self.policy_hash.trim() != policy_hash
            || announced_mesh != Some(self.mesh_id.as_str())
            || announced_policy != Some(self.policy_hash.as_str())
            || self.attestation_hash.trim() != direct_admission_attestation_hash(attestation)
        {
            return Err(MeshRequirementRejectReason::BuildProofInvalid);
        }
        Ok(())
    }

    pub fn to_proto(&self) -> proto_node::DirectNodeAdmissionProof {
        proto_node::DirectNodeAdmissionProof {
            version: self.version,
            sender_id: self.sender_id.clone(),
            mesh_id: self.mesh_id.clone(),
            policy_hash: self.policy_hash.clone(),
            attestation_hash: self.attestation_hash.clone(),
            timestamp_unix_ms: self.timestamp_unix_ms,
            signature_algorithm: self.signature_algorithm.clone(),
            signature: self.signature.clone(),
        }
    }

    pub fn from_proto(
        value: &proto_node::DirectNodeAdmissionProof,
    ) -> Result<Self, MeshRequirementRejectReason> {
        let proof = Self {
            version: value.version,
            sender_id: value.sender_id.clone(),
            mesh_id: value.mesh_id.clone(),
            policy_hash: value.policy_hash.clone(),
            attestation_hash: value.attestation_hash.clone(),
            timestamp_unix_ms: value.timestamp_unix_ms,
            signature_algorithm: value.signature_algorithm.clone(),
            signature: value.signature.clone(),
        };
        proof.validate_shape()?;
        Ok(proof)
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>, MeshRequirementRejectReason> {
        self.validate_unsigned_shape()?;
        let mut buf = Vec::with_capacity(192);
        buf.extend_from_slice(DIRECT_NODE_ADMISSION_PROOF_DOMAIN_TAG);
        buf.extend_from_slice(&self.version.to_le_bytes());
        write_bytes(&mut buf, &self.sender_id);
        write_string(&mut buf, self.mesh_id.trim());
        write_string(&mut buf, self.policy_hash.trim());
        write_string(&mut buf, self.attestation_hash.trim());
        buf.extend_from_slice(&self.timestamp_unix_ms.to_le_bytes());
        write_string(&mut buf, self.signature_algorithm.trim());
        Ok(buf)
    }

    pub fn validate_shape(&self) -> Result<(), MeshRequirementRejectReason> {
        if self.version != DIRECT_NODE_ADMISSION_PROOF_VERSION
            || self.sender_id.len() != 32
            || self.mesh_id.trim().is_empty()
            || self.policy_hash.trim().is_empty()
            || self.attestation_hash.trim().is_empty()
            || self.signature_algorithm.trim() != ED25519_SIGNATURE_ALGORITHM
        {
            return Err(MeshRequirementRejectReason::BuildProofInvalid);
        }
        if self.signature.len() != 64 {
            return Err(MeshRequirementRejectReason::BuildProofInvalid);
        }
        Ok(())
    }

    pub(crate) fn validate_unsigned_shape(&self) -> Result<(), MeshRequirementRejectReason> {
        if self.version != DIRECT_NODE_ADMISSION_PROOF_VERSION
            || self.sender_id.len() != 32
            || self.mesh_id.trim().is_empty()
            || self.policy_hash.trim().is_empty()
            || self.attestation_hash.trim().is_empty()
            || self.signature_algorithm.trim() != ED25519_SIGNATURE_ALGORITHM
        {
            return Err(MeshRequirementRejectReason::BuildProofInvalid);
        }
        Ok(())
    }

    pub fn verify_for_live_sender(
        &self,
        live_sender_id: &[u8],
        now_unix_ms: u64,
    ) -> Result<(), MeshRequirementRejectReason> {
        self.validate_shape()?;
        if live_sender_id.len() != 32 || self.sender_id.as_slice() != live_sender_id {
            return Err(MeshRequirementRejectReason::DirectProofSenderIdMismatch);
        }
        let skew = self.timestamp_unix_ms.abs_diff(now_unix_ms);
        if skew > DIRECT_NODE_ADMISSION_PROOF_MAX_CLOCK_SKEW_MS {
            return Err(MeshRequirementRejectReason::DirectProofStale);
        }
        let verifying_key = ed25519_dalek::VerifyingKey::from_bytes(
            &live_sender_id
                .try_into()
                .map_err(|_| MeshRequirementRejectReason::BuildProofInvalid)?,
        )
        .map_err(|_| MeshRequirementRejectReason::BuildProofInvalid)?;
        let signature = ed25519_dalek::Signature::from_bytes(
            &self
                .signature
                .as_slice()
                .try_into()
                .map_err(|_| MeshRequirementRejectReason::BuildProofInvalid)?,
        );
        verifying_key
            .verify_strict(&self.canonical_bytes()?, &signature)
            .map_err(|_| MeshRequirementRejectReason::BuildProofInvalid)
    }
}
