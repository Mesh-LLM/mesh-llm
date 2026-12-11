use super::prompt::confirm_yes_no;
use super::service_paths::ServiceInstallContext;
use super::service_plugin_store::service_plugin_store;
use super::service_runner::{CliServiceCommandRunner, ServiceCommandRunner};
use super::summary::{
    print_runtime_install_result, print_service_install_result, print_setup_summary,
};
use super::{
    SetupActions, SetupConfirmPrompt, SetupEnvironment, SetupGitHubStarPlan, SetupOptions,
    SetupPlan, SetupPluginStore, SetupPrompter, SetupStep,
    github::{SetupGitHubOutcome, execute_github_star_plan},
    github_runner::{GhCommandRunner, ProcessGhCommandRunner},
    plan_setup,
    plugin_disclosure::{PluginDisclosurePlan, plan, render},
    service::{ServiceInstallReport, install_service},
};
use crate::default_plugins::{
    DEFAULT_PLUGINS, DefaultPlugin, SetupPluginsOutcome, install_default_plugins,
    install_default_plugins_from_catalog, pending_default_plugins, read_setup_catalog, retry_helps,
};
use crate::runtime_native::{
    NativeRuntimeConfigSelection, SetupNativeRuntimeOptions, SetupNativeRuntimeOutcome,
    SetupNativeRuntimePruneResult, install_and_prune_native_runtime_for_setup,
};
use anyhow::{Result, anyhow};
use mesh_llm_plugin_manager::PluginInstallOptions;
use std::future::Future;
use std::io::Write;
use std::path::PathBuf;
use std::pin::Pin;

#[derive(Clone, Copy, Debug)]
pub struct SetupCommandArgs<'a> {
    pub options: SetupOptions,
    pub environment: SetupEnvironment,
    pub configured: NativeRuntimeConfigSelection<'a>,
    /// Experimental `--plugin-disclosure`: show what setup will install
    /// before the default plugins download.
    pub plugin_disclosure: bool,
}

pub async fn run_setup<P, A>(
    options: SetupOptions,
    environment: SetupEnvironment,
    prompter: &mut P,
    actions: &mut A,
) -> Result<SetupPlan>
where
    P: SetupPrompter,
    A: SetupActions,
    A::Error: Into<anyhow::Error>,
{
    let plan = plan_setup(options, environment, prompter).map_err(anyhow::Error::new)?;
    for step in plan.core_steps.iter().copied() {
        actions.run_step(step).await.map_err(Into::into)?;
    }
    actions
        .handle_github_star(plan.github_star, prompter)
        .await
        .map_err(Into::into)?;
    Ok(plan)
}

pub async fn run_setup_command(args: SetupCommandArgs<'_>) -> Result<()> {
    let mut prompter = CliSetupPrompter;
    let mut actions = CliSetupActions::new(
        args.environment,
        args.configured,
        args.options.verbose,
        plan(args.options, args.environment, args.plugin_disclosure),
    );
    let plan = run_setup(args.options, args.environment, &mut prompter, &mut actions).await?;
    print_setup_summary(&plan, &actions, args.options.verbose);
    Ok(())
}

struct CliSetupPrompter;

impl SetupPrompter for CliSetupPrompter {
    fn confirm(&mut self, prompt: SetupConfirmPrompt) -> Option<bool> {
        confirm_yes_no(prompt.message)
    }
}

pub(crate) struct CliSetupActions<'a> {
    environment: SetupEnvironment,
    configured: NativeRuntimeConfigSelection<'a>,
    pub(crate) runtime_outcome: Option<SetupNativeRuntimeOutcome>,
    pub(crate) plugins_outcome: SetupPluginsOutcome,
    service_context: Option<ServiceInstallContext>,
    service_runner: Box<dyn ServiceCommandRunner>,
    github_runner: Box<dyn GhCommandRunner>,
    /// Where the plugin step reads the catalog; `None` reads the environment's.
    plugin_options: Option<PluginInstallOptions>,
    pub(crate) service_outcome: SetupServiceOutcome,
    pub(crate) github_outcome: SetupGitHubOutcome,
    verbose: bool,
    /// `--plugin-disclosure` plan; `Off` keeps today's behavior.
    plugin_disclosure: PluginDisclosurePlan,
}

impl<'a> CliSetupActions<'a> {
    pub(crate) fn new(
        environment: SetupEnvironment,
        configured: NativeRuntimeConfigSelection<'a>,
        verbose: bool,
        plugin_disclosure: PluginDisclosurePlan,
    ) -> Self {
        Self::with_support(
            environment,
            configured,
            None,
            Box::new(CliServiceCommandRunner),
            Box::new(ProcessGhCommandRunner::default()),
            verbose,
            plugin_disclosure,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_support(
        environment: SetupEnvironment,
        configured: NativeRuntimeConfigSelection<'a>,
        service_context: Option<ServiceInstallContext>,
        service_runner: Box<dyn ServiceCommandRunner>,
        github_runner: Box<dyn GhCommandRunner>,
        verbose: bool,
        plugin_disclosure: PluginDisclosurePlan,
    ) -> Self {
        Self {
            environment,
            configured,
            runtime_outcome: None,
            plugins_outcome: SetupPluginsOutcome::NotRequested,
            service_context,
            service_runner,
            github_runner,
            plugin_options: None,
            service_outcome: SetupServiceOutcome::NotRequested,
            github_outcome: SetupGitHubOutcome::NotEvaluated,
            verbose,
            plugin_disclosure,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_service_support(
        environment: SetupEnvironment,
        configured: NativeRuntimeConfigSelection<'a>,
        service_context: ServiceInstallContext,
        service_runner: Box<dyn ServiceCommandRunner>,
        github_runner: Box<dyn GhCommandRunner>,
    ) -> Self {
        let mut actions = Self::with_support(
            environment,
            configured,
            Some(service_context),
            service_runner,
            github_runner,
            false,
            PluginDisclosurePlan::Off,
        );
        // A refused loopback port: the plugin step fails at once and tests
        // never reach the network or a real plugin store.
        actions.plugin_options = Some(PluginInstallOptions {
            store_root: std::env::temp_dir().join("mesh-llm-setup-test-unused-plugins"),
            install_root: std::env::temp_dir().join("mesh-llm-setup-test-unused-plugins/installed"),
            catalog_url: "http://127.0.0.1:9/plugins.jsonl".to_string(),
            target: mesh_llm_plugin_manager::PluginTarget::current()
                .expect("tests run on a supported plugin target"),
        });
        actions
    }

    async fn install_runtime(&mut self) -> Result<()> {
        let outcome = install_and_prune_native_runtime_for_setup(SetupNativeRuntimeOptions {
            skip_runtime: false,
            requested_runtime: None,
            manifest_path: None,
            bundle_dirs: &[],
            cache_dir: None,
            configured: self.configured,
            progress: None,
        })
        .await?;
        if self.verbose {
            print_runtime_install_result(&outcome);
        }
        self.runtime_outcome = Some(outcome);
        Ok(())
    }

    fn report_runtime_prune(&self) -> Result<()> {
        let outcome = self
            .runtime_outcome
            .as_ref()
            .ok_or_else(|| anyhow!("setup runtime prune step ran before runtime install"))?;
        let mut err = mesh_llm_events::console_err();
        match &outcome.prune {
            SetupNativeRuntimePruneResult::Skipped => {}
            SetupNativeRuntimePruneResult::Pruned(plan) => {
                if self.verbose {
                    if plan.remove_dirs.is_empty() {
                        writeln!(err, "Native runtime cache is already clean")?;
                    } else {
                        writeln!(
                            err,
                            "Pruned {} inactive native runtime cache entr{}",
                            plan.remove_dirs.len(),
                            if plan.remove_dirs.len() == 1 {
                                "y"
                            } else {
                                "ies"
                            }
                        )?;
                    }
                }
            }
            SetupNativeRuntimePruneResult::Warning(warning) => {
                writeln!(
                    err,
                    "warning: native runtime installed, but cache pruning failed: {warning}"
                )?;
            }
        }
        Ok(())
    }

    /// Install the default plugins. Never fails setup: what went wrong is
    /// printed with the command that retries it, and kept for the summary.
    async fn install_plugins(&mut self, store: SetupPluginStore) -> Result<()> {
        let (options, retry) = match self.plugin_options.clone() {
            Some(options) => (Ok(options), RetryStore::Invoking),
            None => match self.plugin_install_options(store) {
                Ok((options, retry)) => (Ok(options), retry),
                Err(error) if store == SetupPluginStore::Service => {
                    (Err(error), RetryStore::UnknownService)
                }
                Err(error) => (Err(error), RetryStore::Invoking),
            },
        };
        let mut pending = DEFAULT_PLUGINS.to_vec();
        let outcome = match options {
            Ok(options) => match pending_default_plugins(&options.store_root) {
                Err(error) => SetupPluginsOutcome::Unavailable(format!("{error:#}")),
                Ok(offered_pending) if offered_pending.is_empty() => {
                    SetupPluginsOutcome::AlreadyOffered
                }
                Ok(offered_pending) => {
                    pending = offered_pending;
                    if self.plugin_disclosure == PluginDisclosurePlan::Off {
                        announce_default_plugins(&pending);
                        let mut progress = crate::plugin::CliPluginProgress::default();
                        let outcome =
                            install_default_plugins(&pending, &options, &mut progress).await;
                        progress.finish();
                        outcome
                    } else {
                        self.disclosed_install(&pending, &options).await
                    }
                }
            },
            Err(error) => SetupPluginsOutcome::Unavailable(format!("{error:#}")),
        };
        print_plugins_warnings(&outcome, &retry, &pending);
        self.plugins_outcome = outcome;
        Ok(())
    }

    /// `--plugin-disclosure`: read the catalog first so the disclosure shows
    /// the concrete pin, show what will install, ask per plugin in attended
    /// setup, then install what was accepted. Never fails setup.
    async fn disclosed_install(
        &self,
        pending: &[DefaultPlugin],
        options: &PluginInstallOptions,
    ) -> SetupPluginsOutcome {
        let mut err = mesh_llm_events::console_err();
        let catalog = match read_setup_catalog(options).await {
            Ok(catalog) => catalog,
            Err(error) => return SetupPluginsOutcome::Unavailable(format!("{error:#}")),
        };
        let _ = writeln!(err, "{}", render(pending, &catalog, &options.store_root));
        let selected = self.select_disclosed_plugins(pending);
        if selected.is_empty() {
            let _ = writeln!(
                err,
                "◇ Skipped the default plugins. Install later with `mesh-llm plugins install {}`.",
                default_plugin_names(pending)
            );
            return SetupPluginsOutcome::NotRequested;
        }
        let mut progress = crate::plugin::CliPluginProgress::default();
        let outcome =
            install_default_plugins_from_catalog(&selected, &catalog, options, &mut progress).await;
        progress.finish();
        self.print_disclosed_install_paths(&outcome, options);
        outcome
    }

    /// The per-plugin choice behind the disclosure: attended setup asks for
    /// each plugin by name; unattended setup installs all of them and says
    /// so. Declined plugins are not recorded as offered, so a later setup
    /// offers them again.
    fn select_disclosed_plugins(&self, pending: &[DefaultPlugin]) -> Vec<DefaultPlugin> {
        let mut err = mesh_llm_events::console_err();
        match self.plugin_disclosure {
            PluginDisclosurePlan::Attended => {
                let mut selected = Vec::new();
                for plugin in pending {
                    if confirm_yes_no(&format!("Install {}?", plugin.name)).unwrap_or(false) {
                        selected.push(*plugin);
                    }
                }
                selected
            }
            _ => {
                let _ = writeln!(
                    err,
                    "◇ Installing without prompting. Skip: --skip-plugin-install"
                );
                pending.to_vec()
            }
        }
    }

    /// Where each installed plugin landed, closing the disclosure's story.
    fn print_disclosed_install_paths(
        &self,
        outcome: &SetupPluginsOutcome,
        options: &PluginInstallOptions,
    ) {
        let SetupPluginsOutcome::Finished { installed, .. } = outcome else {
            return;
        };
        if installed.is_empty() {
            return;
        }
        let mut err = mesh_llm_events::console_err();
        for name in installed {
            let _ = writeln!(
                err,
                "   → {}",
                options.store_root.join("installed").join(name).display()
            );
        }
    }

    /// Install into the store the node will read: the invoking shell's, or,
    /// when setup also installs and starts the service, the service's. Also
    /// returns where a retry has to install.
    fn plugin_install_options(
        &self,
        store: SetupPluginStore,
    ) -> Result<(PluginInstallOptions, RetryStore)> {
        let mut options = PluginInstallOptions::from_env()?;
        let mut retry = RetryStore::Invoking;
        if store == SetupPluginStore::Service {
            let context = match self.service_context.clone() {
                Some(context) => context,
                None => ServiceInstallContext::detect(self.environment.platform, true)?,
            };
            let root = service_plugin_store(&context)?;
            if root != options.store_root {
                options.install_root = root.join("installed");
                options.store_root = root.clone();
                retry = RetryStore::Service(root);
            }
        }
        if self.verbose {
            let _ = writeln!(
                mesh_llm_events::console_err(),
                "Plugin store: {}",
                options.store_root.display()
            );
        }
        Ok((options, retry))
    }

    fn install_service(&mut self) -> Result<()> {
        let context = match self.service_context.clone() {
            Some(context) => context,
            None => ServiceInstallContext::detect(self.environment.platform, true)?,
        };
        let report = install_service(&context, self.service_runner.as_mut())?;
        print_service_install_result(&report, self.verbose);
        self.service_outcome = SetupServiceOutcome::Installed(report);
        Ok(())
    }

    fn print_service_guidance(&self) {
        let mut err = mesh_llm_events::console_err();
        let _ = writeln!(
            err,
            "Service not installed. Run `mesh-llm setup --service` to enable it later."
        );
    }
}

/// Where the printed retry command has to install: `plugins install`
/// uses the invoking shell's store, which is not always the one setup chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RetryStore {
    Invoking,
    /// The service reads this store, not the invoking shell's.
    Service(PathBuf),
    /// The service's store could not be determined.
    UnknownService,
}

impl RetryStore {
    /// How to retry `plugins`: `mesh-llm plugins install` takes their names.
    pub(crate) fn hint(&self, plugins: &[String]) -> String {
        self.hint_for(plugins, cfg!(windows))
    }

    /// `hint` in PowerShell syntax when `powershell`, else POSIX shell.
    pub(crate) fn hint_for(&self, plugins: &[String], powershell: bool) -> String {
        let opt_out = "or pass --skip-plugin-install to setup to opt out.";
        let install = format!("mesh-llm plugins install {}", plugins.join(" "));
        let with_store = |store: &str| {
            if powershell {
                format!(
                    "$env:MESH_LLM_PLUGIN_DIR = '{}'; {install}",
                    store.replace('\'', "''")
                )
            } else {
                format!("MESH_LLM_PLUGIN_DIR={} {install}", shell_quote(store))
            }
        };
        match self {
            Self::Invoking => format!("Retry with `{install}`, {opt_out}"),
            Self::Service(root) => format!(
                "Retry with `{}` to install into the store the service reads, {opt_out}",
                with_store(&root.to_string_lossy())
            ),
            Self::UnknownService => format!(
                "Once the service's plugin store can be read, retry with `{}`, {opt_out}",
                if powershell {
                    format!("$env:MESH_LLM_PLUGIN_DIR = '<that store>'; {install}")
                } else {
                    format!("MESH_LLM_PLUGIN_DIR=<that store> {install}")
                }
            ),
        }
    }
}

/// `value` as one POSIX shell word.
fn shell_quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/._-+:@%".contains(c))
    {
        return value.to_string();
    }
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// The pending plugins' names, space-separated, for retry hints.
fn default_plugin_names(pending: &[DefaultPlugin]) -> String {
    pending
        .iter()
        .map(|plugin| plugin.name)
        .collect::<Vec<_>>()
        .join(" ")
}

/// Setup installs and enables these without a prompt, so say so before the
/// catalog is read and anything downloads.
fn announce_default_plugins(pending: &[DefaultPlugin]) {
    let names: Vec<&str> = pending.iter().map(|plugin| plugin.name).collect();
    let _ = writeln!(
        mesh_llm_events::console_err(),
        "Installing the default plugins ({}) from the plugin catalog; pass --skip-plugin-install to skip this.",
        names.join(", ")
    );
}

fn print_plugins_warnings(
    outcome: &SetupPluginsOutcome,
    retry: &RetryStore,
    pending: &[DefaultPlugin],
) {
    let mut err = mesh_llm_events::console_err();
    let pending: Vec<String> = pending
        .iter()
        .map(|plugin| plugin.name.to_string())
        .collect();
    match outcome {
        SetupPluginsOutcome::Unavailable(reason) => {
            let _ = writeln!(
                err,
                "warning: could not install the default plugins ({}): {reason}. {}",
                pending.join(", "),
                retry.hint(&pending)
            );
        }
        SetupPluginsOutcome::Finished {
            unavailable,
            failed,
            record_error,
            ..
        } => {
            for (name, reason) in unavailable {
                let _ = writeln!(err, "warning: plugin {name} was not installed: {reason}");
            }
            for (name, reason) in failed {
                let _ = writeln!(err, "warning: could not install plugin {name}: {reason}");
            }
            let retryable: Vec<String> = failed
                .iter()
                .filter(|(_, reason)| retry_helps(reason))
                .map(|(name, _)| name.clone())
                .collect();
            if !retryable.is_empty() {
                let _ = writeln!(err, "{}", retry.hint(&retryable));
            }
            if let Some(error) = record_error {
                let _ = writeln!(
                    err,
                    "warning: could not record that setup offered the default plugins, so the next setup offers them again: {error}"
                );
            }
        }
        SetupPluginsOutcome::NotRequested | SetupPluginsOutcome::AlreadyOffered => {}
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SetupServiceOutcome {
    NotRequested,
    Installed(ServiceInstallReport),
    PrintedGuidance,
}

impl SetupActions for CliSetupActions<'_> {
    type Error = anyhow::Error;
    type GitHubStarFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), Self::Error>> + 'a>>
    where
        Self: 'a;
    type StepFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), Self::Error>> + 'a>>
    where
        Self: 'a;

    fn run_step(&mut self, step: SetupStep) -> Self::StepFuture<'_> {
        Box::pin(async move {
            match step {
                SetupStep::InstallRuntime => self.install_runtime().await,
                SetupStep::PruneInactiveRuntimes => self.report_runtime_prune(),
                SetupStep::InstallPlugins(store) => self.install_plugins(store).await,
                SetupStep::InstallService => self.install_service(),
                SetupStep::PrintServiceGuidance => {
                    self.service_outcome = SetupServiceOutcome::PrintedGuidance;
                    self.print_service_guidance();
                    Ok(())
                }
            }
        })
    }

    fn handle_github_star<'a>(
        &'a mut self,
        plan: SetupGitHubStarPlan,
        prompter: &'a mut dyn super::SetupPrompter,
    ) -> Self::GitHubStarFuture<'a> {
        Box::pin(async move {
            self.github_outcome =
                execute_github_star_plan(plan, &mut *self.github_runner, prompter);
            Ok(())
        })
    }
}
