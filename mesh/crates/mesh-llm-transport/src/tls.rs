//! Which certificate authorities Mesh trusts when it connects to a relay.
use iroh::tls::CaTlsConfig;

/// Trust the authorities Windows trusts, then the bundled ones.
///
/// Antivirus programs and company networks that inspect HTTPS sign every
/// connection with an authority of their own, which only Windows knows. The
/// bundled list stays as a second chance: Windows downloads most of its roots
/// when they are first needed, and cannot always do that.
#[cfg(windows)]
pub fn relay_tls_config() -> CaTlsConfig {
    windows::tls_config(webpki_root_certs::TLS_SERVER_ROOT_CERTS.to_vec())
}

/// Trust the bundled authorities.
#[cfg(not(windows))]
pub fn relay_tls_config() -> CaTlsConfig {
    CaTlsConfig::embedded()
}

#[cfg(windows)]
mod windows {
    use iroh::tls::CaTlsConfig;
    use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
    use rustls::pki_types::{CertificateDer, DnsName, ServerName, UnixTime};
    use rustls::{DigitallySignedStruct, Error, SignatureScheme};
    use std::sync::Arc;

    pub(super) fn tls_config(extra_roots: Vec<CertificateDer<'static>>) -> CaTlsConfig {
        let system = CaTlsConfig::system().with_extra_roots(extra_roots);
        CaTlsConfig::custom_server_cert_verifier(Arc::new(move |provider| {
            Ok(Arc::new(RelayVerifier(
                system.server_cert_verifier(provider)?,
            )))
        }))
    }

    /// Relay host names end with a dot, which certificates never have. Windows
    /// compares the two as they are and refuses every relay, so it gets the name
    /// without the dot. Everything else is its own answer.
    #[derive(Debug)]
    struct RelayVerifier(Arc<dyn ServerCertVerifier>);

    fn without_final_dot(name: &ServerName<'_>) -> Option<ServerName<'static>> {
        let ServerName::DnsName(name) = name else {
            return None;
        };
        let name = name.as_ref().strip_suffix('.')?;
        Some(ServerName::DnsName(
            DnsName::try_from(name.to_owned()).ok()?,
        ))
    }

    impl ServerCertVerifier for RelayVerifier {
        fn verify_server_cert(
            &self,
            end_entity: &CertificateDer<'_>,
            intermediates: &[CertificateDer<'_>],
            server_name: &ServerName<'_>,
            ocsp_response: &[u8],
            now: UnixTime,
        ) -> Result<ServerCertVerified, Error> {
            let dotless = without_final_dot(server_name);
            self.0.verify_server_cert(
                end_entity,
                intermediates,
                dotless.as_ref().unwrap_or(server_name),
                ocsp_response,
                now,
            )
        }

        fn verify_tls12_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            self.0.verify_tls12_signature(message, cert, dss)
        }

        fn verify_tls13_signature(
            &self,
            message: &[u8],
            cert: &CertificateDer<'_>,
            dss: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, Error> {
            self.0.verify_tls13_signature(message, cert, dss)
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            self.0.supported_verify_schemes()
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use rcgen::{BasicConstraints, CertificateParams, CertifiedIssuer, DnType, IsCa, KeyPair};
        use rustls::CertificateError;

        /// The answer of Windows for `asked`, given a certificate for
        /// `relay.example.com` from an authority that is trusted or not.
        fn verify(asked: &str, trusted: bool) -> Result<ServerCertVerified, Error> {
            let mut authority = CertificateParams::new(Vec::new()).unwrap();
            authority.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            // Under one name for both, Windows takes the relay for a self-signed one.
            authority
                .distinguished_name
                .push(DnType::CommonName, "Test authority");
            let authority =
                CertifiedIssuer::self_signed(authority, KeyPair::generate().unwrap()).unwrap();
            let relay = CertificateParams::new(vec!["relay.example.com".to_owned()])
                .unwrap()
                .signed_by(&KeyPair::generate().unwrap(), &authority)
                .unwrap();
            let roots = trusted.then(|| authority.der().clone());
            tls_config(roots.into_iter().collect())
                .server_cert_verifier(iroh::tls::default_provider())
                .unwrap()
                .verify_server_cert(
                    relay.der(),
                    &[],
                    &ServerName::try_from(asked.to_owned()).unwrap(),
                    &[],
                    UnixTime::now(),
                )
        }

        #[test]
        fn a_relay_name_with_a_final_dot_matches_its_certificate() {
            verify("relay.example.com.", true).expect("with the dot");
            verify("relay.example.com", true).expect("without the dot");
        }

        #[test]
        fn another_name_or_an_unknown_authority_is_still_refused() {
            let refused = |asked: &str, trusted, reason| {
                assert_eq!(
                    verify(asked, trusted).expect_err(asked),
                    Error::InvalidCertificate(reason),
                    "{asked}"
                );
            };
            for asked in [
                "other.example.com.",
                "example.com.",
                "relay.example.com.test.",
            ] {
                refused(asked, true, CertificateError::NotValidForName);
            }
            refused("relay.example.com.", false, CertificateError::UnknownIssuer);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::relay_tls_config;

    #[test]
    fn the_authorities_load_on_this_system() {
        relay_tls_config()
            .client_config(iroh::tls::default_provider())
            .expect("relay TLS configuration");
    }
}
