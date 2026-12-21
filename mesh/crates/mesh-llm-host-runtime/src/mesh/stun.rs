use super::*;
use iroh::Watcher;

/// Provenance of a public IPv4 candidate advertised in the invite token.
///
/// The #1300 defect was exactly that these two were indistinguishable: a
/// locally enumerated interface address carries the *bound* port, which a
/// port-remapping host never verifies externally.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PublicAddr {
    /// Observed by a relay probe (QAD) through the endpoint's own socket, so
    /// the tuple includes the NAT-mapped port by construction.
    Observed(std::net::SocketAddr),
    /// Enumerated from local interfaces. The port is the bound port and was
    /// never verified externally; only fills a gap when nothing better exists.
    LocallyEnumerated(std::net::SocketAddr),
    /// The host's published UDP forward for our bound port (vast.ai
    /// `PUBLIC_IPADDR` + `VAST_UDP_PORT_<port>`). Taken from the host's own
    /// configuration, not probed, so it is not marked externally verified.
    Forwarded(std::net::SocketAddr),
    /// A relay report observed address-dependent IPv4 mappings. Public IPv4
    /// candidates in `EndpointAddr` come from the same untrusted report/local
    /// mixture and must be suppressed from the invite.
    RejectPublicIpv4,
}

fn locally_enumerated_public_ipv4(
    endpoint_addr: &iroh::EndpointAddr,
) -> Option<std::net::SocketAddr> {
    endpoint_addr
        .ip_addrs()
        .copied()
        .find(is_public_ipv4_candidate)
}

fn observed_public_ipv4(report: &iroh::unstable_net_report::NetReport) -> Option<PublicAddr> {
    if report.mapping_varies_by_dest_ipv4 == Some(true) {
        tracing::warn!(
            "QUIC endpoint public address varies by probe destination \
             (address-dependent mapping); direct UDP unlikely, not advertising it"
        );
        return Some(PublicAddr::RejectPublicIpv4);
    }
    report
        .global_v4
        .map(std::net::SocketAddr::V4)
        .map(PublicAddr::Observed)
}

/// The net report's observed address. An embedded node being stopped doesn't
/// wait for the report and observes nothing; outside the embedded SDK the
/// cancellation never resolves.
async fn wait_for_observed_public_ipv4(endpoint: &iroh::Endpoint) -> Option<PublicAddr> {
    tokio::select! {
        biased;
        _ = crate::sdk::embedded_shutdown::cancelled() => None,
        observed = observe_public_ipv4(endpoint) => observed,
    }
}

/// Wait (bounded by `iroh::NET_REPORT_TIMEOUT`) for a net report yielding a
/// usable observed public IPv4.
async fn observe_public_ipv4(endpoint: &iroh::Endpoint) -> Option<PublicAddr> {
    let mut net_report = endpoint.net_report();
    let deadline =
        tokio::time::Instant::now() + std::time::Duration::from_secs(iroh::NET_REPORT_TIMEOUT);

    loop {
        if let Some(report) = net_report.get() {
            return observed_public_ipv4(&report);
        }

        let remaining = deadline
            .checked_duration_since(tokio::time::Instant::now())
            .unwrap_or_default();
        match tokio::time::timeout(remaining, net_report.updated()).await {
            Ok(Ok(_)) => {}
            Ok(Err(_)) | Err(_) => {
                tracing::warn!(
                    "QUIC endpoint could not discover a public address \
                     (net report unavailable within timeout)"
                );
                return None;
            }
        }
    }
}

/// The address to advertise for direct connectivity, with its provenance.
///
/// Prefers the externally observed tuple from the endpoint's net report: a QAD
/// probe reply carries the NAT-mapped port, which local interface enumeration
/// cannot know. Falls back to a locally enumerated public candidate only when
/// no net report can complete (`relays_configured = false`) or one completes
/// without a usable observation — preserving relay-less hosts, whose port is
/// logged as unverified.
/// The host's published UDP forward for one of the endpoint's bound ports.
fn published_forward(endpoint: &iroh::Endpoint) -> Option<std::net::SocketAddr> {
    endpoint.bound_sockets().into_iter().find_map(|bound| {
        crate::mesh::node::forwarded_external_addrs(
            Some(bound.port()),
            crate::mesh::node::host_env_var,
        )
        .into_iter()
        .find(|forward| forward.is_ipv4() == bound.is_ipv4())
    })
}

pub(crate) async fn stun_public_addr(
    endpoint: &iroh::Endpoint,
    relays_configured: bool,
) -> Option<PublicAddr> {
    // A static forward the host publishes is the tuple inbound packets really
    // arrive on. It outranks the relay-observed one, which only reflects how
    // our outgoing packets leave (on vast.ai, public-ip:bind-port, which
    // nothing forwards inbound). Relay discovery still runs first, so iroh
    // keeps any observed tuple on another IP as a further candidate.
    let forwarded = published_forward(endpoint);
    let observed = if relays_configured {
        wait_for_observed_public_ipv4(endpoint).await
    } else {
        None
    };
    let chosen = choose_public_addr(forwarded, observed, || {
        locally_enumerated_public_ipv4(&endpoint.addr())
    });
    log_public_addr(chosen);
    chosen
}

/// Published forward, then relay-observed, then locally enumerated.
fn choose_public_addr(
    forwarded: Option<std::net::SocketAddr>,
    observed: Option<PublicAddr>,
    enumerated: impl FnOnce() -> Option<std::net::SocketAddr>,
) -> Option<PublicAddr> {
    forwarded
        .map(PublicAddr::Forwarded)
        .or(observed)
        .or_else(|| enumerated().map(PublicAddr::LocallyEnumerated))
}

fn log_public_addr(chosen: Option<PublicAddr>) {
    let (addr, source) = match chosen {
        Some(PublicAddr::Forwarded(addr)) => (addr, "host's published port forward"),
        Some(PublicAddr::Observed(addr)) => (addr, "observed by relay probe"),
        Some(PublicAddr::LocallyEnumerated(addr)) => {
            (addr, "locally enumerated; port not externally verified")
        }
        _ => return,
    };
    tracing::info!(%addr, source, "QUIC endpoint public address");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_forward_outranks_the_relay_observed_tuple() {
        let fwd: std::net::SocketAddr = "182.221.142.251:42306".parse().unwrap();
        let qad = PublicAddr::Observed("182.221.142.251:41000".parse().unwrap());
        let local: std::net::SocketAddr = "182.221.142.251:41000".parse().unwrap();
        assert_eq!(
            choose_public_addr(Some(fwd), Some(qad), || Some(local)),
            Some(PublicAddr::Forwarded(fwd))
        );
        assert_eq!(
            choose_public_addr(None, Some(qad), || Some(local)),
            Some(qad)
        );
        assert_eq!(
            choose_public_addr(None, None, || Some(local)),
            Some(PublicAddr::LocallyEnumerated(local))
        );
    }

    fn observed_report(
        global_v4: Option<std::net::SocketAddrV4>,
        mapping_varies: Option<bool>,
    ) -> iroh::unstable_net_report::NetReport {
        let mut report = iroh::unstable_net_report::NetReport::default();
        report.udp_v4 = true;
        report.global_v4 = global_v4;
        report.mapping_varies_by_dest_ipv4 = mapping_varies;
        report
    }

    #[test]
    fn observed_tuple_preserves_nat_mapped_port() {
        // The #1300 shape: container binds 41842, NAT maps it to 23555. The
        // relay-observed tuple carries the mapped port; the locally enumerated
        // candidate (same IP, port 41842) must never win over it.
        let mapped = std::net::SocketAddrV4::new("213.5.72.196".parse().unwrap(), 23_555);
        let report = observed_report(Some(mapped), Some(false));

        assert_eq!(
            observed_public_ipv4(&report),
            Some(PublicAddr::Observed(std::net::SocketAddr::from(mapped)))
        );
    }

    #[test]
    fn observed_tuple_rejected_when_mapping_varies_by_destination() {
        let mapped = std::net::SocketAddrV4::new("213.5.72.196".parse().unwrap(), 23_555);
        let report = observed_report(Some(mapped), Some(true));

        assert_eq!(
            observed_public_ipv4(&report),
            Some(PublicAddr::RejectPublicIpv4)
        );
    }

    #[test]
    fn unmeasured_mapping_variance_is_still_accepted() {
        // Only one relay probed: variance is None, which is not evidence of
        // an address-dependent mapping.
        let mapped = std::net::SocketAddrV4::new("213.5.72.196".parse().unwrap(), 23_555);
        let report = observed_report(Some(mapped), None);

        assert_eq!(
            observed_public_ipv4(&report),
            Some(PublicAddr::Observed(std::net::SocketAddr::from(mapped)))
        );
    }

    #[test]
    fn no_observation_yields_none() {
        assert_eq!(observed_public_ipv4(&observed_report(None, None)), None);
    }

    #[test]
    fn enumeration_fallback_finds_public_ipv4() {
        let endpoint_id = iroh::SecretKey::generate().public();
        let addr = iroh::EndpointAddr::new(endpoint_id)
            .with_ip_addr(std::net::SocketAddr::from(([9, 9, 9, 9], 45_678)));

        assert_eq!(
            locally_enumerated_public_ipv4(&addr),
            Some(std::net::SocketAddr::from(([9, 9, 9, 9], 45_678)))
        );
    }

    #[test]
    fn enumeration_ignores_private_addrs() {
        let endpoint_id = iroh::SecretKey::generate().public();
        let addr = iroh::EndpointAddr::new(endpoint_id)
            .with_ip_addr(std::net::SocketAddr::from(([192, 168, 1, 8], 45_678)));

        assert_eq!(locally_enumerated_public_ipv4(&addr), None);
    }

    #[test]
    fn merge_observed_replaces_enumerated_candidate_on_same_ip() {
        use crate::mesh::node_identity::merge_public_addr_into_advertisement;

        // Exact #1300 field shape: the container's local interface holds the
        // public IP with the bound port (41842); the relay observed the same
        // IP behind the NAT-mapped port (23555). The observed tuple must
        // replace the enumerated one — advertising both leaves the dead
        // candidate first in the token's BTreeSet.
        let endpoint_id = iroh::SecretKey::generate().public();
        let mut addr = iroh::EndpointAddr::new(endpoint_id)
            .with_ip_addr(std::net::SocketAddr::from(([213, 5, 72, 196], 41_842)));
        let observed =
            PublicAddr::Observed(std::net::SocketAddr::from(([213, 5, 72, 196], 23_555)));

        merge_public_addr_into_advertisement(&mut addr, &observed);

        let ip_addrs: Vec<_> = addr.ip_addrs().copied().collect();
        assert_eq!(
            ip_addrs,
            vec![std::net::SocketAddr::from(([213, 5, 72, 196], 23_555))]
        );
    }

    #[test]
    fn merge_enumerated_only_fills_a_gap() {
        use crate::mesh::node_identity::merge_public_addr_into_advertisement;

        // An enumerated candidate must not displace an existing public one.
        let endpoint_id = iroh::SecretKey::generate().public();
        let existing = std::net::SocketAddr::from(([93, 184, 216, 34], 9));
        let mut addr = iroh::EndpointAddr::new(endpoint_id).with_ip_addr(existing);
        let enumerated_addr = std::net::SocketAddr::from(([213, 5, 72, 211], 41_842));
        let enumerated = PublicAddr::LocallyEnumerated(enumerated_addr);

        merge_public_addr_into_advertisement(&mut addr, &enumerated);

        assert!(addr.ip_addrs().copied().any(|a| a == existing));
        assert!(!addr.ip_addrs().copied().any(|a| a == enumerated_addr));
    }

    #[test]
    fn merge_enumerated_inserts_when_no_public_candidate_exists() {
        use crate::mesh::node_identity::merge_public_addr_into_advertisement;

        // Relay-less host: enumeration is the only source, and it must still
        // fill a completely empty advertisement.
        let endpoint_id = iroh::SecretKey::generate().public();
        let mut addr = iroh::EndpointAddr::new(endpoint_id)
            .with_ip_addr(std::net::SocketAddr::from(([192, 168, 1, 8], 45_678)));
        let enumerated_addr = std::net::SocketAddr::from(([213, 5, 72, 211], 41_842));
        let enumerated = PublicAddr::LocallyEnumerated(enumerated_addr);

        merge_public_addr_into_advertisement(&mut addr, &enumerated);

        assert!(addr.ip_addrs().copied().any(|a| a == enumerated_addr));
    }

    #[test]
    fn merge_rejected_mapping_removes_public_ipv4_candidates() {
        use crate::mesh::node_identity::merge_public_addr_into_advertisement;

        let endpoint_id = iroh::SecretKey::generate().public();
        let private = std::net::SocketAddr::from(([192, 168, 1, 8], 41_842));
        let public_bound = std::net::SocketAddr::from(([213, 5, 72, 196], 41_842));
        let public_observed = std::net::SocketAddr::from(([213, 5, 72, 196], 23_555));
        let mut addr = iroh::EndpointAddr::new(endpoint_id)
            .with_ip_addr(private)
            .with_ip_addr(public_bound)
            .with_ip_addr(public_observed);

        merge_public_addr_into_advertisement(&mut addr, &PublicAddr::RejectPublicIpv4);

        assert!(
            addr.ip_addrs()
                .copied()
                .any(|candidate| candidate == private)
        );
        assert!(
            !addr
                .ip_addrs()
                .copied()
                .any(|candidate| candidate == public_bound)
        );
        assert!(
            !addr
                .ip_addrs()
                .copied()
                .any(|candidate| candidate == public_observed)
        );
    }
}
