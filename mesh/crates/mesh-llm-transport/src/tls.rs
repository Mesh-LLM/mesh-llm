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
    CaTlsConfig::system().with_extra_roots(webpki_root_certs::TLS_SERVER_ROOT_CERTS.iter().cloned())
}

/// Trust the bundled authorities.
#[cfg(not(windows))]
pub fn relay_tls_config() -> CaTlsConfig {
    CaTlsConfig::embedded()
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
