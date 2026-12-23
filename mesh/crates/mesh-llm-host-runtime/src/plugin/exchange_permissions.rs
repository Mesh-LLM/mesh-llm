//! Active subscription checks distinguish deliberate removal from missing permissions.
use mesh_llm_config::{
    OPENAI_EXCHANGE_ENDPOINTS, OpenAiExchangeFailurePolicy, OpenAiExchangeGrant,
};

use super::PluginManager;
use super::proto;
use std::collections::BTreeMap;

impl PluginManager {
    /// Whether a plugin can stop an exchange, by denying it or by failing
    /// closed. One that only observes cannot.
    pub(crate) async fn has_admission_hooks(&self) -> bool {
        // One snapshot for both checks: an owner apply in between must not let
        // each half pass under a different grant.
        let grants = self.exchange_grant_snapshot();
        if grants.values().any(|grant| {
            grant.admission || grant.failure_policy == OpenAiExchangeFailurePolicy::Required
        }) {
            return true;
        }
        // A required declaration short of a permission fails closed whatever
        // its grant says.
        for endpoint in OPENAI_EXCHANGE_ENDPOINTS {
            if self
                .preflight_grants(&grants, endpoint)
                .await
                .required_failure
            {
                return true;
            }
        }
        false
    }
    pub(in crate::plugin) async fn exchange_permissions_preflight(
        &self,
        endpoint: &str,
    ) -> super::PhaseResult {
        self.preflight_grants(&self.exchange_grant_snapshot(), endpoint)
            .await
    }
    async fn preflight_grants(
        &self,
        grants: &BTreeMap<String, OpenAiExchangeGrant>,
        endpoint: &str,
    ) -> super::PhaseResult {
        let mut result = super::PhaseResult::default();
        for (name, grant) in grants {
            if !grant
                .endpoints
                .iter()
                .any(|subscribed| subscribed == endpoint)
                || grant.phases.is_empty()
            {
                continue;
            }
            let manifest = match self.inner.plugins.get(name) {
                Some(plugin) => plugin.manifest_snapshot().await,
                None => None,
            };
            let declaration = manifest
                .as_ref()
                .and_then(|manifest| manifest.openai_exchange_hook.as_deref());
            let Some(declaration) = declaration else {
                result.required_failure |=
                    grant.failure_policy == OpenAiExchangeFailurePolicy::Required;
                result.incomplete = true;
                result.evidence_unavailable = true;
                self.inner
                    .exchange_health
                    .lock()
                    .unwrap()
                    .entry(name.clone())
                    .or_default()
                    .permissions_unavailable = true;
                continue;
            };
            let active = declaration
                .phases
                .iter()
                .any(|phase| subscribes(Some(declaration), Some(grant), endpoint, phase));
            if !active {
                continue;
            }
            self.refresh_exchange_permissions_status(name, Some(declaration));
            if mesh_llm_plugin::openai_exchange::negotiate_openai_exchange(
                Some(declaration),
                Some(grant),
            )
            .is_err()
            {
                result.required_failure = true;
                result.incomplete = true;
                result.evidence_unavailable = true;
            }
        }
        result
    }
    pub(in crate::plugin) fn refresh_exchange_permissions_status(
        &self,
        name: &str,
        declaration: Option<&proto::OpenAiExchangeHookManifest>,
    ) {
        let grant = self.effective_exchange_grant(name);
        let active = declaration
            .zip(grant.as_ref())
            .is_some_and(|(declaration, grant)| {
                declaration
                    .endpoints
                    .iter()
                    .any(|endpoint| grant.endpoints.contains(endpoint))
                    && declaration
                        .phases
                        .iter()
                        .any(|phase| grant.phases.contains(phase))
            });
        let subscribed = grant
            .as_ref()
            .is_some_and(|grant| !grant.endpoints.is_empty() && !grant.phases.is_empty());
        let unavailable = (declaration.is_none() && subscribed)
            || (active
                && mesh_llm_plugin::openai_exchange::negotiate_openai_exchange(
                    declaration,
                    grant.as_ref(),
                )
                .is_err());
        self.inner
            .exchange_health
            .lock()
            .unwrap()
            .entry(name.into())
            .or_default()
            .permissions_unavailable = unavailable;
    }

    pub(in crate::plugin) fn granted_exchange_subscription(
        &self,
        name: &str,
        declaration: Option<&proto::OpenAiExchangeHookManifest>,
        endpoint: &str,
        phase: &str,
    ) -> anyhow::Result<Option<OpenAiExchangeGrant>> {
        let grant = self.effective_exchange_grant(name);
        if !subscribes(declaration, grant.as_ref(), endpoint, phase) {
            return Ok(None);
        }
        let negotiated = mesh_llm_plugin::openai_exchange::negotiate_openai_exchange(
            declaration,
            grant.as_ref(),
        );
        self.inner
            .exchange_health
            .lock()
            .unwrap()
            .entry(name.into())
            .or_default()
            .permissions_unavailable = negotiated.is_err();
        negotiated
    }
}

pub(crate) fn subscribes(
    declaration: Option<&proto::OpenAiExchangeHookManifest>,
    grant: Option<&OpenAiExchangeGrant>,
    endpoint: &str,
    phase: &str,
) -> bool {
    declaration.zip(grant).is_some_and(|(declaration, grant)| {
        declaration.endpoints.iter().any(|value| value == endpoint)
            && declaration.phases.iter().any(|value| value == phase)
            && grant.endpoints.iter().any(|value| value == endpoint)
            && grant.phases.iter().any(|value| value == phase)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mesh_llm_plugin::openai_exchange::{negotiate_openai_exchange, openai_exchange_hook};

    #[tokio::test]
    async fn status_refresh_preserves_unavailable_subscription_until_grant_removed() {
        use super::super::config::{ExternalPluginSpec, PluginHostMode, ResolvedPlugins};
        let declaration = openai_exchange_hook("observe");
        let grant = OpenAiExchangeGrant {
            endpoints: declaration.endpoints,
            phases: declaration.phases,
            metadata: true,
            deadline_ms: 100,
            max_body_bytes: 1024,
            max_queue_bytes: 1024,
            max_in_flight: 1,
            failure_policy: mesh_llm_config::OpenAiExchangeFailurePolicy::Required,
            ..Default::default()
        };
        let spec = ExternalPluginSpec {
            operation_bindings: Vec::new(),
            name: "deferred-observer".into(),
            command: "must-not-start-deferred-observer".into(),
            args: Vec::new(),
            #[cfg(test)]
            test_url: None,
            env: Default::default(),
            settings: Default::default(),
            startup: super::super::PluginStartupOptions {
                lazy_start: true,
                ..Default::default()
            },
            web_ui_enabled: None,
            web_ui_primary_tab: None,
            endpoint_models: None,
            installed_metadata: None,
            openai_exchange_grant: Some(Box::new(grant)),
        };
        let (tx, _rx) = tokio::sync::mpsc::channel(4);
        let manager = PluginManager::start(
            &ResolvedPlugins {
                externals: vec![spec],
                inactive: Vec::new(),
            },
            PluginHostMode {
                mesh_visibility: mesh_llm_plugin::MeshVisibility::Private,
            },
            tx,
        )
        .await
        .unwrap();
        assert_eq!(
            manager
                .exchange_permissions_preflight("chat_completions")
                .await
                .error_status(),
            Some(503)
        );
        // Status projection refreshes against an absent live manifest for a
        // deferred/restarting process. It must retain the operator's warning.
        manager.refresh_exchange_permissions_status("deferred-observer", None);
        assert_eq!(
            manager.exchange_health_status("deferred-observer"),
            "permissions_unavailable"
        );
        manager
            .apply_exchange_grants(&mesh_llm_config::MeshConfig::default())
            .await;
        manager.refresh_exchange_permissions_status("deferred-observer", None);
        assert_eq!(
            manager.exchange_health_status("deferred-observer"),
            "disabled"
        );
        manager.shutdown().await;
    }

    /// Both the withheld and the restored admission refuse a live session, so
    /// an apply between them must not let one through.
    #[tokio::test]
    async fn an_apply_during_the_live_session_check_cannot_let_a_session_through() {
        use super::super::selected_attempt_test_support::{
            config_with_grants, declared_hooks_manager, full_hook_grant,
        };
        use futures_util::FutureExt;
        let restored = full_hook_grant();
        let withheld = OpenAiExchangeGrant {
            endpoints: vec!["responses".into()],
            admission: false,
            ..full_hook_grant()
        };
        let observing = OpenAiExchangeGrant {
            admission: false,
            ..full_hook_grant()
        };
        let manager = declared_hooks_manager(&[
            ("observer", false, None),
            ("policy", true, Some(restored.clone())),
        ])
        .await
        .unwrap();
        let config = |policy| config_with_grants(&[("observer", &observing), ("policy", policy)]);
        manager.apply_exchange_grants(&config(&withheld)).await;

        let held = manager.inner.plugins["observer"].hold_manifest().await;
        let mut check = Box::pin(manager.has_admission_hooks());
        assert!((&mut check).now_or_never().is_none());
        manager.apply_exchange_grants(&config(&restored)).await;
        drop(held);
        assert!(check.await);
        manager.shutdown().await;
    }

    #[test]
    fn reduced_permissions_remain_active_but_complete_removal_disables() {
        let mut declaration = openai_exchange_hook("observe");
        declaration.required = true;
        declaration.request_body = true;
        declaration.metadata = true;
        let full = OpenAiExchangeGrant {
            endpoints: declaration.endpoints.clone(),
            phases: declaration.phases.clone(),
            request_body: true,
            metadata: true,
            deadline_ms: 100,
            max_body_bytes: 1024,
            max_queue_bytes: 1024,
            max_in_flight: 1,
            ..Default::default()
        };
        assert!(
            negotiate_openai_exchange(Some(&declaration), Some(&full))
                .unwrap()
                .is_some()
        );
        for reduced in [
            OpenAiExchangeGrant {
                request_body: false,
                ..full.clone()
            },
            OpenAiExchangeGrant {
                metadata: false,
                ..full.clone()
            },
        ] {
            assert!(subscribes(
                Some(&declaration),
                Some(&reduced),
                "chat_completions",
                "request_received"
            ));
            assert!(negotiate_openai_exchange(Some(&declaration), Some(&reduced)).is_err());
        }
        assert!(!subscribes(
            Some(&declaration),
            None,
            "chat_completions",
            "request_received"
        ));
        let removed = OpenAiExchangeGrant {
            endpoints: vec!["responses".into()],
            ..full
        };
        assert!(!subscribes(
            Some(&declaration),
            Some(&removed),
            "chat_completions",
            "request_received"
        ));
    }
}
