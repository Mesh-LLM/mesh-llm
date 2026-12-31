/// Controls whether iroh's DNS resolver falls back to public resolvers
/// (Cloudflare, Google, Quad9) when the system DNS resolver fails or has no
/// nameservers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DnsFallbackMode {
    Never,
    IfSystemEmpty,
    Deferred,
}

/// Network transport settings.
#[derive(Clone, Debug, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct NetworkConfig {
    #[serde(default)]
    pub dns_fallback: Option<DnsFallbackMode>,
    /// Set by `MESH_LLM_DNS_FALLBACK` for this process only. Never saved,
    /// so an applied config cannot write the variable into `config.toml`.
    #[serde(skip)]
    pub dns_fallback_override: Option<DnsFallbackMode>,
    /// Whether to ask the router to forward a port to this node, over UPnP,
    /// PCP or NAT-PMP. Unset means on.
    #[serde(default)]
    pub port_mapping: Option<bool>,
    /// Set by `MESH_LLM_NO_PORT_MAPPING` for this process only. Never saved,
    /// so an applied config cannot write the variable into `config.toml`.
    #[serde(skip)]
    pub port_mapping_override: Option<bool>,
    /// iroh relay URLs. `--relay` replaces this list for one run; empty keeps
    /// the built-in relays.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub iroh_relays: Vec<String>,
    /// Nostr relay URLs for mesh discovery and publishing. `--nostr-relay`
    /// replaces this list for one run; empty keeps the built-in relays.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nostr_relays: Vec<String>,
}

impl NetworkConfig {
    pub fn effective_dns_fallback(&self) -> Option<DnsFallbackMode> {
        self.dns_fallback_override.or(self.dns_fallback)
    }

    pub fn port_mapping_enabled(&self) -> bool {
        self.port_mapping_override.or(self.port_mapping) != Some(false)
    }

    /// One problem per relay URL the runtime would refuse, as
    /// `(path, message)`. The rules follow the clients that read the lists:
    /// iroh dials `http` and `ws` as plain and every other scheme as `wss`,
    /// so only those four schemes with a host reach a relay, and it looks up
    /// `--relay-auth` tokens by the raw entry, so a padded entry loses its
    /// token; the Nostr client takes only `ws://` and `wss://` and treats any
    /// other entry as a relay that never answers.
    pub fn relay_url_problems(&self) -> Vec<(String, String)> {
        let mut problems = Vec::new();
        for (index, relay) in self.iroh_relays.iter().enumerate() {
            if let Err(reason) = iroh_relay_url_problem(relay) {
                let path = format!("network.iroh_relays[{index}]");
                problems.push((path.clone(), format!("{path} `{relay}` {reason}")));
            }
        }
        for (index, relay) in self.nostr_relays.iter().enumerate() {
            if let Err(reason) = nostr_relay_url_problem(relay) {
                let path = format!("network.nostr_relays[{index}]");
                problems.push((path.clone(), format!("{path} `{relay}` {reason}")));
            }
        }
        problems
    }
}

fn iroh_relay_url_problem(relay: &str) -> Result<(), String> {
    if relay.trim() != relay {
        return Err("has leading or trailing whitespace".to_string());
    }
    let url = url::Url::parse(relay).map_err(|err| format!("is not a valid URL ({err})"))?;
    match url.scheme() {
        "http" | "https" | "ws" | "wss" if url.host_str().is_some() => Ok(()),
        _ => Err("must be an http, https, ws or wss URL with a host".to_string()),
    }
}

fn nostr_relay_url_problem(relay: &str) -> Result<(), String> {
    if relay.matches("://").nth(1).is_some() {
        return Err("has more than one `://`".to_string());
    }
    let url = url::Url::parse(relay).map_err(|err| format!("is not a valid URL ({err})"))?;
    match url.scheme() {
        "ws" | "wss" => Ok(()),
        _ => Err("must use ws:// or wss://".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::{DnsFallbackMode, NetworkConfig};
    use crate::{config_to_toml, parse_config_toml};

    #[test]
    fn dns_fallback_defaults_to_unset_and_parses_all_modes() {
        let parse = |toml: &str| parse_config_toml(toml).unwrap();
        assert_eq!(parse("").network.effective_dns_fallback(), None);
        assert_eq!(
            parse("[network]\ndns_fallback = \"never\"\n")
                .network
                .effective_dns_fallback(),
            Some(DnsFallbackMode::Never)
        );
        assert_eq!(
            parse("[network]\ndns_fallback = \"if-system-empty\"\n")
                .network
                .effective_dns_fallback(),
            Some(DnsFallbackMode::IfSystemEmpty)
        );
        assert_eq!(
            parse("[network]\ndns_fallback = \"deferred\"\n")
                .network
                .effective_dns_fallback(),
            Some(DnsFallbackMode::Deferred)
        );
    }

    #[test]
    fn relay_lists_parse_survive_a_reload_and_stay_out_of_a_config_without_them() {
        let toml = "[network]
iroh_relays = [\"https://relay.example/\"]
nostr_relays = [\"wss://nostr.example\"]
";
        let config = parse_config_toml(toml).unwrap();
        assert_eq!(
            config.network.iroh_relays,
            vec!["https://relay.example/".to_string()]
        );
        assert_eq!(
            config.network.nostr_relays,
            vec!["wss://nostr.example".to_string()]
        );
        let reloaded = parse_config_toml(&config_to_toml(&config).unwrap()).unwrap();
        assert_eq!(reloaded.network, config.network);
        let empty = config_to_toml(&parse_config_toml("").unwrap()).unwrap();
        assert!(!empty.contains("relays"), "{empty}");
    }

    #[test]
    fn dns_fallback_survives_a_save_and_reload() {
        let config = parse_config_toml("[network]\ndns_fallback = \"never\"\n").unwrap();
        let reloaded = parse_config_toml(&config_to_toml(&config).unwrap()).unwrap();
        assert_eq!(reloaded.network.dns_fallback, Some(DnsFallbackMode::Never));
    }

    #[test]
    fn dns_fallback_override_wins_but_is_never_saved() {
        let mut config = parse_config_toml("[network]\ndns_fallback = \"deferred\"\n").unwrap();
        config.network.dns_fallback_override = Some(DnsFallbackMode::Never);
        assert_eq!(
            config.network.effective_dns_fallback(),
            Some(DnsFallbackMode::Never)
        );

        let reloaded = parse_config_toml(&config_to_toml(&config).unwrap()).unwrap();
        assert_eq!(
            reloaded.network.dns_fallback,
            Some(DnsFallbackMode::Deferred)
        );
        assert_eq!(reloaded.network.dns_fallback_override, None);
        assert_eq!(
            reloaded.network.effective_dns_fallback(),
            Some(DnsFallbackMode::Deferred)
        );
    }

    #[test]
    fn port_mapping_is_on_unless_the_config_turns_it_off() {
        let parse = |toml: &str| parse_config_toml(toml).unwrap().network;
        assert!(parse("").port_mapping_enabled());
        assert!(parse("[network]\nport_mapping = true\n").port_mapping_enabled());
        assert!(!parse("[network]\nport_mapping = false\n").port_mapping_enabled());
    }

    #[test]
    fn port_mapping_survives_a_reload_and_its_override_is_never_saved() {
        let mut config = parse_config_toml("[network]\nport_mapping = false\n").unwrap();
        config.network.port_mapping_override = Some(true);
        assert!(config.network.port_mapping_enabled());

        let reloaded = parse_config_toml(&config_to_toml(&config).unwrap()).unwrap();
        assert_eq!(reloaded.network.port_mapping, Some(false));
        assert_eq!(reloaded.network.port_mapping_override, None);
        assert!(!reloaded.network.port_mapping_enabled());
    }

    #[test]
    fn relay_url_problems_name_each_bad_entry_with_its_own_rule() {
        let network = NetworkConfig {
            iroh_relays: vec![
                "https://relay.example/".to_string(),
                "not a url".to_string(),
                // iroh dials ws:// and wss:// too, so these are not flagged.
                "wss://iroh.example".to_string(),
                "ws://127.0.0.1:3340".to_string(),
                // Parse as URLs but never reach a relay.
                "ftp://relay.example".to_string(),
                "mailto:ops@example.com".to_string(),
                // Misses its --relay-auth token.
                " https://padded.example/ ".to_string(),
            ],
            nostr_relays: vec![
                "wss://nostr.example".to_string(),
                "ws://127.0.0.1:7777".to_string(),
                "https://nostr.example".to_string(),
                "wss://a.example://b".to_string(),
                "nostr.example".to_string(),
            ],
            ..NetworkConfig::default()
        };
        let paths: Vec<String> = network
            .relay_url_problems()
            .into_iter()
            .map(|(path, message)| {
                assert!(message.starts_with(&path), "{message}");
                path
            })
            .collect();
        assert_eq!(
            paths,
            vec![
                "network.iroh_relays[1]",
                "network.iroh_relays[4]",
                "network.iroh_relays[5]",
                "network.iroh_relays[6]",
                "network.nostr_relays[2]",
                "network.nostr_relays[3]",
                "network.nostr_relays[4]",
            ]
        );
        assert!(NetworkConfig::default().relay_url_problems().is_empty());
    }
}
