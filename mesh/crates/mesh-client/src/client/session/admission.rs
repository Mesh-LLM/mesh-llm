//! Bind an invite, authenticated peer and mesh policy before using any relayed data.

use anyhow::{Context, Result, anyhow, ensure};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use iroh::{EndpointAddr, EndpointId, SecretKey};
use mesh_llm_membership::{
    release_attestation::ReleaseBuildAttestation,
    requirements::{
        BootstrapStatus, DirectNodeAdmissionProof, DirectPeerProofStatus, MeshRequirementDecision,
        MeshRequirementEvaluationInput, MeshRequirementRejectReason, SignedBootstrapToken,
        SignedMeshGenesisPolicy, evaluate_direct_peer_admission, peer_release_attestation_status,
    },
    signed_record::{NODE_RECORD, VerifiedRecord},
};
use mesh_llm_protocol::{
    decode_limit::{MAX_MESSAGE_MEMORY, node_record_memory},
    proto::node::{self, NodeRecord, PeerAnnouncement, transport_addr},
    protocol::{NODE_PROTOCOL_GENERATION, validate_node_record},
};
use prost::Message;
use std::sync::Arc;

pub(super) struct Invite {
    pub addresses: Vec<EndpointAddr>,
    pub scope: Scope,
}

#[derive(Clone, Default)]
pub(super) struct Scope {
    pub mesh_id: Option<String>,
    policy: Option<Arc<SignedBootstrapToken>>,
}

impl Invite {
    pub fn decode(token: &str) -> Result<Self> {
        let bytes = URL_SAFE_NO_PAD
            .decode(token)
            .context("invalid mesh invite encoding")?;
        let value: serde_json::Value =
            serde_json::from_slice(&bytes).context("invalid mesh invite")?;
        if value.get("serialized_addrs").is_none() {
            let addr = serde_json::from_value(value).context("invalid mesh endpoint invite")?;
            return Ok(Self {
                addresses: vec![addr],
                scope: Scope::default(),
            });
        }
        let token: SignedBootstrapToken =
            serde_json::from_value(value).context("invalid signed mesh invite")?;
        token.verify().map_err(rejected)?;
        let addresses = token
            .serialized_addrs
            .iter()
            .map(|addr| serde_json::from_slice(addr))
            .collect::<Result<Vec<_>, _>>()?;
        ensure!(
            !addresses.is_empty(),
            "signed mesh invite contains no addresses"
        );
        Ok(Self {
            addresses,
            scope: Scope {
                mesh_id: Some(token.mesh_id.clone()),
                policy: Some(Arc::new(token)),
            },
        })
    }
}

impl Scope {
    pub fn for_join(&self, invite: &Scope, has_joined: bool) -> Result<Self> {
        if !has_joined {
            return Ok(invite.clone());
        }
        if let (Some(current), Some(next)) = (&self.mesh_id, &invite.mesh_id) {
            ensure!(current == next, "invite belongs to a different mesh");
        }
        if let (Some(current), Some(next)) = (&self.policy, &invite.policy) {
            ensure!(
                current.policy_hash == next.policy_hash
                    && current.origin_sign_public_key == next.origin_sign_public_key,
                "invite policy conflict"
            );
        }
        ensure!(
            self.policy.is_some() || invite.policy.is_none(),
            "start a new session to join a policy-bound mesh"
        );
        Ok(self.clone())
    }

    pub fn announce(&self, key: &SecretKey) -> Result<PeerAnnouncement> {
        let mut entry = PeerAnnouncement {
            endpoint_id: key.public().as_bytes().to_vec(),
            role: node::NodeRole::Client.into(),
            serialized_addr: serde_json::to_vec(&EndpointAddr::new(key.public()))?,
            version: Some(env!("CARGO_PKG_VERSION").into()),
            mesh_id: self.mesh_id.clone(),
            ..Default::default()
        };
        if let Some(token) = &self.policy {
            entry.mesh_policy_hash = Some(token.policy_hash.clone());
            entry.direct_admission_proof = Some(
                DirectNodeAdmissionProof::sign_for_endpoint(
                    key,
                    &token.mesh_id,
                    &token.policy_hash,
                    None,
                )
                .map_err(rejected)?
                .to_proto(),
            );
            self.validate(key.public(), &entry)?;
        }
        Ok(entry)
    }

    pub fn validate(&self, peer: EndpointId, entry: &PeerAnnouncement) -> Result<()> {
        if let Some(expected) = &self.mesh_id {
            ensure!(
                entry.mesh_id.as_ref() == Some(expected),
                "peer belongs to a different mesh"
            );
        }
        let Some(token) = &self.policy else {
            ensure!(
                entry.mesh_policy_hash.is_none() && entry.genesis_policy.is_none(),
                "a signed invite is required for this mesh"
            );
            return Ok(());
        };
        if let Some(signed) = &entry.genesis_policy {
            let signed = SignedMeshGenesisPolicy::from_proto(signed).map_err(rejected)?;
            signed.verify().map_err(rejected)?;
            ensure!(
                signed.policy == token.genesis_policy
                    && signed.origin_sign_public_key == token.origin_sign_public_key,
                "peer genesis policy conflicts with invite"
            );
        }
        let attestation = entry
            .release_attestation
            .as_ref()
            .map(ReleaseBuildAttestation::from_proto);
        let proof = entry
            .direct_admission_proof
            .as_ref()
            .context("missing direct admission proof")?;
        DirectNodeAdmissionProof::from_proto(proof)
            .map_err(rejected)?
            .verify_membership(
                peer,
                &token.mesh_id,
                &token.policy_hash,
                entry.mesh_id.as_deref(),
                entry.mesh_policy_hash.as_deref(),
                attestation.as_ref(),
            )
            .map_err(rejected)?;
        let input = MeshRequirementEvaluationInput {
            advertised_node_version: entry.version.clone(),
            negotiated_protocol_generation: Some(NODE_PROTOCOL_GENERATION),
            policy_hash: entry.mesh_policy_hash.clone(),
            release_attestation: peer_release_attestation_status(attestation.as_ref()),
            direct_proof: DirectPeerProofStatus::Verified,
            bootstrap: BootstrapStatus::Valid,
        };
        match evaluate_direct_peer_admission(Some(&token.genesis_policy), &input) {
            MeshRequirementDecision::Accepted => Ok(()),
            MeshRequirementDecision::Rejected(reason) => Err(rejected(reason)),
        }
    }

    pub fn requires_signed_gossip(&self) -> bool {
        self.policy
            .as_ref()
            .is_some_and(|token| token.genesis_policy.requirements.require_signed_gossip)
    }
}

fn rejected(reason: MeshRequirementRejectReason) -> anyhow::Error {
    anyhow!("{}", reason.code())
}

pub(super) fn signed_hint(record: &node::SignedNodeRecord, now: u64) -> Option<EndpointAddr> {
    let verified = VerifiedRecord::verify(NODE_RECORD, &record.signed, &record.signature).ok()?;
    if !verified.is_fresh_at(now) {
        return None;
    }
    // Hints retain only the address, so only one decoded record is live at a time.
    node_record_memory(verified.body()).filter(|size| *size <= MAX_MESSAGE_MEMORY)?;
    let record = NodeRecord::decode(verified.body()).ok()?;
    validate_node_record(&record).ok()?;
    if record.role() != node::NodeRole::Host {
        return None;
    }
    let mut addr = EndpointAddr::new(verified.endpoint_id());
    for transport in record.addrs {
        match transport.addr? {
            transport_addr::Addr::Ip(ip) => addr = addr.with_ip_addr(ip.parse().ok()?),
            transport_addr::Addr::RelayUrl(url) => addr = addr.with_relay_url(url.parse().ok()?),
        }
    }
    (!addr.addrs.is_empty()).then_some(addr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_llm_membership::requirements::{MeshGenesisPolicy, MeshRequirements};

    fn signed_scope(require_signed_gossip: bool) -> Scope {
        let owner = mesh_llm_identity::OwnerKeypair::generate();
        let requirements = MeshRequirements {
            require_signed_gossip,
            ..Default::default()
        };
        let policy = MeshGenesisPolicy::new(owner.owner_id(), 1, requirements).unwrap();
        let genesis = SignedMeshGenesisPolicy::sign(policy, &owner).unwrap();
        let addr = EndpointAddr::new(SecretKey::generate().public());
        let token = SignedBootstrapToken::sign(
            vec![serde_json::to_vec(&addr).unwrap()],
            &genesis,
            None,
            &owner,
        )
        .unwrap();
        Scope {
            mesh_id: Some(token.mesh_id.clone()),
            policy: Some(Arc::new(token)),
        }
    }

    #[tokio::test]
    async fn an_offline_signed_invite_does_not_allow_unsigned_fallback() {
        let scope = signed_scope(true);
        let signed =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(scope.policy.as_deref().unwrap()).unwrap());
        let foreign = super::super::tests::peer(&[]).await;
        let unsigned = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&foreign.addr()).unwrap());
        for tokens in [[signed.clone(), unsigned.clone()], [unsigned, signed]] {
            let error = super::super::ClientSession::start(&tokens)
                .await
                .err()
                .unwrap();
            assert!(error.to_string().contains("different mesh"));
        }
        foreign.close().await;
    }

    #[test]
    fn joins_preserve_the_admitted_scope_even_when_the_initial_peer_has_no_mesh_id() {
        let unsigned = Scope::default();
        let signed = signed_scope(true);
        assert!(!unsigned.requires_signed_gossip());
        assert!(!signed_scope(false).requires_signed_gossip());
        assert!(
            unsigned
                .for_join(&signed, false)
                .unwrap()
                .requires_signed_gossip()
        );
        assert!(unsigned.for_join(&signed, true).is_err());
        assert!(unsigned.for_join(&unsigned, true).is_ok());
        for invite in [&unsigned, &signed] {
            assert!(
                signed
                    .for_join(invite, true)
                    .unwrap()
                    .requires_signed_gossip()
            );
        }
        assert!(signed.for_join(&signed_scope(true), true).is_err());
        let mut conflicting = signed_scope(false);
        conflicting.mesh_id.clone_from(&signed.mesh_id);
        assert!(signed.for_join(&conflicting, true).is_err());
    }

    #[test]
    fn signed_hints_require_a_fresh_authentic_host_record() {
        let key = SecretKey::generate();
        let now = mesh_llm_membership::requirements::current_time_unix_ms();
        let ip = "127.0.0.1:9337";
        let record = NodeRecord {
            role: node::NodeRole::Host.into(),
            http_port: Some(9337),
            addrs: vec![node::TransportAddr {
                addr: Some(transport_addr::Addr::Ip(ip.into())),
            }],
            ..Default::default()
        };
        let sign = |record: &NodeRecord| {
            let signed = VerifiedRecord::sign(
                NODE_RECORD,
                key.as_signing_key(),
                1,
                now,
                &record.encode_to_vec(),
            );
            node::SignedNodeRecord {
                signed: signed.signed_bytes().to_vec(),
                signature: signed.signature().to_vec(),
                hop: None,
            }
        };
        let mut signed = sign(&record);
        assert_eq!(
            signed_hint(&signed, now),
            Some(EndpointAddr::new(key.public()).with_ip_addr(ip.parse().unwrap()))
        );
        assert!(signed_hint(&signed, now + NODE_RECORD.max_age_ms + 1).is_none());
        let unsigned =
            EndpointAddr::new(SecretKey::generate().public()).with_ip_addr(ip.parse().unwrap());
        let frame = node::GossipFrame {
            peers: vec![PeerAnnouncement {
                role: node::NodeRole::Host.into(),
                endpoint_id: unsigned.id.as_bytes().to_vec(),
                serialized_addr: serde_json::to_vec(&unsigned).unwrap(),
                ..Default::default()
            }],
            signed_records: vec![signed.clone()],
            ..Default::default()
        };
        let strict = signed_scope(true);
        assert_eq!(
            super::super::gossip::peer_hints(frame.clone(), &strict, 0),
            [EndpointAddr::new(key.public()).with_ip_addr(ip.parse().unwrap())]
        );
        assert_eq!(
            super::super::gossip::peer_hints(frame, &Scope::default(), 0),
            [unsigned]
        );
        let mut oversized = record.clone();
        oversized.served_models = vec![Default::default(); 64];
        assert!(signed_hint(&sign(&oversized), now).is_none());
        signed.signature[0] ^= 1;
        assert!(signed_hint(&signed, now).is_none());
        let client = NodeRecord {
            role: node::NodeRole::Client.into(),
            ..record
        };
        assert!(signed_hint(&sign(&client), now).is_none());
    }

    #[test]
    fn tampered_and_expired_signed_invites_are_rejected() {
        let owner = mesh_llm_identity::OwnerKeypair::generate();
        let addr = EndpointAddr::new(SecretKey::generate().public());
        let policy =
            MeshGenesisPolicy::new(owner.owner_id(), 1, MeshRequirements::default()).unwrap();
        let signed = SignedMeshGenesisPolicy::sign(policy, &owner).unwrap();
        let mut token = SignedBootstrapToken::sign(
            vec![serde_json::to_vec(&addr).unwrap()],
            &signed,
            None,
            &owner,
        )
        .unwrap();
        let encode = |token: &SignedBootstrapToken| {
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(token).unwrap())
        };
        let invite = Invite::decode(&encode(&token)).unwrap();
        assert_eq!(invite.addresses, [addr]);
        let client = SecretKey::generate();
        let mut self_announcement = invite.scope.announce(&client).unwrap();
        invite
            .scope
            .validate(client.public(), &self_announcement)
            .unwrap();
        assert!(
            Scope::default()
                .validate(client.public(), &self_announcement)
                .is_err()
        );
        self_announcement.direct_admission_proof = None;
        assert!(
            invite
                .scope
                .validate(client.public(), &self_announcement)
                .is_err()
        );
        token.mesh_id.push('x');
        assert!(Invite::decode(&encode(&token)).is_err());
        let expired =
            SignedBootstrapToken::sign(token.serialized_addrs, &signed, Some(1), &owner).unwrap();
        assert!(Invite::decode(&encode(&expired)).is_err());
    }
}
