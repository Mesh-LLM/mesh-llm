use super::picker::{PICKER_MESSAGE, PickerOutcome, multi_select};
use super::prompt::confirm_yes_no;
use super::service_paths::ServiceInstallContext;
use super::service_plugin_store::service_plugin_store;
use super::service_runner::{CliServiceCommandRunner, ServiceCommandRunner};
use super::summary::{
    print_runtime_install_result, print_service_install_result, print_setup_summary,
};
use super::{
    SetupActions, SetupConfirmPrompt, SetupEnvironment, SetupGitHubStarPlan, SetupOptions,
    SetupPlan, SetupPluginStore, SetupPromptDefault, SetupPromptKind, SetupPrompter,
    SetupServicePlan, SetupStep,
    github::{SetupGitHubOutcome, execute_github_star_plan},
    github_runner::{GhCommandRunner, ProcessGhCommandRunner},
    plan_setup,
    plugin_disclosure::{PluginDisclosurePlan, plan, plugin_rows, render, render_record},
    service::{ServiceInstallReport, install_service},
};
use crate::default_plugins::{
    DEFAULT_PLUGINS, DefaultPlugin, SetupPluginsOutcome, install_default_plugins_from_catalog,
    pending_default_plugins, pending_default_plugins_across, read_setup_catalog, retry_helps,
};
use crate::runtime_native::{
    NativeRuntimeConfigSelection, SetupNativeRuntimeOptions, SetupNativeRuntimeOutcome,
    SetupNativeRuntimePruneResult, install_and_prune_native_runtime_for_setup,
};
use anyhow::{Result, anyhow};
use mesh_llm_plugin_manager::{PluginCatalog, PluginInstallOptions};
use std::future::Future;
use std::io::Write;
use std::path::PathBuf;
use std::pin::Pin;

#[derive(Clone, Copy, Debug)]
pub struct SetupCommandArgs<'a> {
    pub options: SetupOptions,
    pub environment: SetupEnvironment,
    pub configured: NativeRuntimeConfigSelection<'a>,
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
    let plan = plan_setup(options, environment).map_err(anyhow::Error::new)?;
    for step in plan.core_steps.iter().copied() {
        actions.run_step(step, prompter).await.map_err(Into::into)?;
    }
    actions
        .handle_github_star(plan.github_star, prompter)
        .await
        .map_err(Into::into)?;
    Ok(plan)
}

pub async fn run_setup_command(args: SetupCommandArgs<'_>) -> Result<()> {
    let planned = plan_setup(args.options, args.environment).map_err(anyhow::Error::new)?;
    print_setup_intro();
    let mut prompter = CliSetupPrompter;
    let mut actions = CliSetupActions::new(
        args.environment,
        args.configured,
        args.options.verbose,
        planned.service,
        plan(args.options, args.environment),
    );
    let plan = run_setup(args.options, args.environment, &mut prompter, &mut actions).await?;
    print_setup_summary(&plan, &actions, args.options.verbose);
    Ok(())
}

/// Setup's introduction, printed before anything else: what mesh-llm is
/// and what this run will do, in the order the prompts arrive.
pub(crate) fn print_setup_intro() {
    let mut err = mesh_llm_events::console_err();
    let _ = writeln!(
        err,
        "◆  Welcome to mesh-llm — setup gets this machine ready to join a mesh."
    );
    let _ = writeln!(
        err,
        "│  It installs what a node needs, recommends plugins, and can install the background service."
    );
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
    /// The plan's service decision; `DecideService` resolves `Ask` to
    /// `Install` or `Skip` during the run, and the plugin store follows it.
    pub(crate) service_plan: SetupServicePlan,
    /// The plugins the disclosure kept, waiting for the install step that
    /// runs after the service question.
    plugin_selection: Option<Vec<DefaultPlugin>>,
    /// The catalog the recommendation read, reused by the install step so
    /// the disclosure and the install agree on the same pins.
    setup_catalog: Option<PluginCatalog>,
    /// How setup's plugin disclosure follows up: attended picks from one
    /// multi-select, unattended installs after the printed disclosure.
    plugin_disclosure: PluginDisclosurePlan,
}

impl<'a> CliSetupActions<'a> {
    pub(crate) fn new(
        environment: SetupEnvironment,
        configured: NativeRuntimeConfigSelection<'a>,
        verbose: bool,
        service_plan: SetupServicePlan,
        plugin_disclosure: PluginDisclosurePlan,
    ) -> Self {
        Self::with_support(
            environment,
            configured,
            None,
            Box::new(CliServiceCommandRunner),
            Box::new(ProcessGhCommandRunner::default()),
            verbose,
            service_plan,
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
        service_plan: SetupServicePlan,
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
            service_plan,
            plugin_selection: None,
            setup_catalog: None,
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
            // Tests drive the steps they name directly; a real run resolves
            // this through DecideService.
            SetupServicePlan::Install,
            PluginDisclosurePlan::Unattended,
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

    /// The default plugins still pending in a store setup might install into.
    ///
    /// The install store is only chosen by the service question, which comes
    /// after this recommendation, so a plugin offered in the invoking shell's
    /// store but never in the service's must still be offered here — otherwise
    /// the service store never receives it. The install step filters the
    /// selection against the store actually chosen, so a plugin offered in the
    /// selected store is still left alone.
    fn pending_default_plugins_for_setup(
        &self,
        invoking: &PluginInstallOptions,
    ) -> Result<Vec<DefaultPlugin>> {
        // Tests pin one store: there is no second candidate to consider.
        if self.plugin_options.is_some() {
            return pending_default_plugins(&invoking.store_root);
        }
        let mut roots = vec![invoking.store_root.clone()];
        if let Some(service_root) = self.service_plugin_store_root()
            && service_root != invoking.store_root
        {
            roots.push(service_root);
        }
        let roots: Vec<&std::path::Path> = roots.iter().map(std::path::PathBuf::as_path).collect();
        pending_default_plugins_across(&roots)
    }

    /// The store the service installs and starts would read, or `None` when
    /// this platform's service store cannot be determined (the install step
    /// then reports it if the service is actually chosen).
    fn service_plugin_store_root(&self) -> Option<PathBuf> {
        let context = match self.service_context.clone() {
            Some(context) => context,
            None => ServiceInstallContext::detect(self.environment.platform, true).ok()?,
        };
        service_plugin_store(&context).ok()
    }

    /// Show what the default plugins do and let the operator keep or drop
    /// each one. Nothing installs here: the store the plugins land in is
    /// only known once the service question is answered. Never fails setup.
    async fn recommend_plugins(&mut self) -> Result<()> {
        let (options, retry) = match self.plugin_options.clone() {
            Some(options) => (Ok(options), RetryStore::Invoking),
            None => match self.plugin_install_options(SetupPluginStore::Invoking) {
                Ok((options, retry)) => (Ok(options), retry),
                Err(error) => (Err(error), RetryStore::Invoking),
            },
        };
        let mut pending = DEFAULT_PLUGINS.to_vec();
        let final_outcome: Option<SetupPluginsOutcome> = match options {
            Ok(options) => match self.pending_default_plugins_for_setup(&options) {
                Err(error) => Some(SetupPluginsOutcome::Unavailable(format!("{error:#}"))),
                Ok(offered_pending) if offered_pending.is_empty() => {
                    Some(SetupPluginsOutcome::AlreadyOffered)
                }
                Ok(offered_pending) => {
                    pending = offered_pending;
                    // `None` leaves the outcome to the install step, which
                    // runs once the service question has been answered.
                    self.collect_plugin_selection(&pending, &options).await
                }
            },
            Err(error) => Some(SetupPluginsOutcome::Unavailable(format!("{error:#}"))),
        };
        if let Some(outcome) = final_outcome {
            print_plugins_warnings(&outcome, &retry, &pending);
            self.plugins_outcome = outcome;
        }
        Ok(())
    }

    /// Read the catalog so the disclosure shows the concrete pin, show what
    /// will install and, attended, pick from one multi-select. Returns the
    /// final outcome when nothing was kept; `None` stores a selection for
    /// the install step. Unchecked plugins are not recorded as offered, so
    /// a later setup offers them again.
    async fn collect_plugin_selection(
        &mut self,
        pending: &[DefaultPlugin],
        options: &PluginInstallOptions,
    ) -> Option<SetupPluginsOutcome> {
        let mut err = mesh_llm_events::console_err();
        let catalog = match read_setup_catalog(options).await {
            Ok(catalog) => catalog,
            Err(error) => return Some(SetupPluginsOutcome::Unavailable(format!("{error:#}"))),
        };
        let selected: Vec<DefaultPlugin> = match self.plugin_disclosure {
            PluginDisclosurePlan::Attended => {
                match multi_select(PICKER_MESSAGE, &plugin_rows(pending, &catalog)) {
                    PickerOutcome::Kept(checks) => {
                        let _ = writeln!(err, "{}", render_record(pending, &catalog, &checks));
                        kept_plugins(pending, &checks)
                    }
                    PickerOutcome::Aborted => {
                        let _ = writeln!(
                            err,
                            "{}",
                            render_record(pending, &catalog, &vec![false; pending.len()])
                        );
                        Vec::new()
                    }
                    PickerOutcome::Unavailable => {
                        // The picker cannot run in this terminal. Say what
                        // setup recommends in the shape unattended setup uses
                        // and install it, instead of reporting a skip nobody
                        // chose — `--skip-plugin-install` is the opt-out.
                        let _ = writeln!(err, "{}", render(pending, &catalog));
                        let _ = writeln!(
                            err,
                            "◇ No picker in this terminal; installing what setup recommends. Skip with --skip-plugin-install."
                        );
                        pending.to_vec()
                    }
                }
            }
            _ => {
                let _ = writeln!(err, "{}", render(pending, &catalog));
                pending.to_vec()
            }
        };
        if selected.is_empty() {
            let _ = writeln!(
                err,
                "◇ Skipped the default plugins. Install later with `mesh-llm plugins install {}`.",
                default_plugin_names(pending)
            );
            return Some(SetupPluginsOutcome::Skipped(
                pending
                    .iter()
                    .map(|plugin| plugin.name.to_string())
                    .collect(),
            ));
        }
        self.setup_catalog = Some(catalog);
        self.plugin_selection = Some(selected);
        None
    }

    /// Install the plugins the recommendation kept, into the store the
    /// service decision selected, so a node the service starts finds them.
    /// Never fails setup.
    async fn install_plugins(&mut self) -> Result<()> {
        let Some(selection) = self.plugin_selection.take() else {
            // The recommend step already recorded why nothing was offered or
            // kept; keep its outcome for the summary.
            return Ok(());
        };
        let store = plugin_store_for(self.service_plan);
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
        let mut err = mesh_llm_events::console_err();
        let (outcome, attempted) = match (options, self.setup_catalog.take()) {
            (Ok(options), Some(catalog)) => match pending_default_plugins(&options.store_root) {
                Err(error) => (
                    SetupPluginsOutcome::Unavailable(format!("{error:#}")),
                    DEFAULT_PLUGINS.to_vec(),
                ),
                Ok(pending) => {
                    let selected: Vec<DefaultPlugin> = selection
                        .into_iter()
                        .filter(|plugin| pending.iter().any(|p| p.name == plugin.name))
                        .collect();
                    if selected.is_empty() {
                        (SetupPluginsOutcome::AlreadyOffered, selected)
                    } else {
                        let _ = writeln!(
                            err,
                            "◇ Installing {} → {} (checksums verified)",
                            selected
                                .iter()
                                .map(|plugin| plugin.name)
                                .collect::<Vec<_>>()
                                .join(", "),
                            options.store_root.join("installed").display()
                        );
                        let mut progress = crate::plugin::QuietPluginProgress::default();
                        let outcome = install_default_plugins_from_catalog(
                            &selected,
                            &catalog,
                            &options,
                            &mut progress,
                        )
                        .await;
                        progress.finish();
                        (outcome, selected)
                    }
                }
            },
            (Ok(_), None) => (
                SetupPluginsOutcome::Unavailable(
                    "the plugin catalog was not read; run setup again".to_string(),
                ),
                DEFAULT_PLUGINS.to_vec(),
            ),
            (Err(error), _) => (
                SetupPluginsOutcome::Unavailable(format!("{error:#}")),
                DEFAULT_PLUGINS.to_vec(),
            ),
        };
        print_plugins_warnings(&outcome, &retry, &attempted);
        self.plugins_outcome = outcome;
        Ok(())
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

    /// Resolve the service plan the run left undecided (`Ask`): ask the
    /// operator now, after the plugin recommendation, so the answer can
    /// select the store the plugins install into.
    fn decide_service(&mut self, prompter: &mut dyn super::SetupPrompter) -> Result<()> {
        let prompt = SetupConfirmPrompt {
            kind: SetupPromptKind::InstallService,
            message: "Install the background service?",
            default: SetupPromptDefault::Yes,
        };
        let accepted = prompt.default.resolve(prompter.confirm(prompt));
        self.service_plan = if accepted {
            SetupServicePlan::Install
        } else {
            SetupServicePlan::Skip
        };
        Ok(())
    }

    fn install_service(&mut self) -> Result<()> {
        if self.service_plan != SetupServicePlan::Install {
            // The operator declined the service question (or the plan never
            // installs one); the summary reads the resolved plan.
            return Ok(());
        }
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

/// The plugins the operator kept, in the order the disclosure listed them.
pub(super) fn kept_plugins(pending: &[DefaultPlugin], checks: &[bool]) -> Vec<DefaultPlugin> {
    pending
        .iter()
        .zip(checks)
        .filter(|(_, check)| **check)
        .map(|(plugin, _)| *plugin)
        .collect()
}

/// Which plugin store the install step targets: the service's when setup is
/// also installing and starting the service, so the node the service starts
/// finds the plugins setup promised it; the invoking process's otherwise.
pub(super) fn plugin_store_for(service_plan: SetupServicePlan) -> SetupPluginStore {
    match service_plan {
        SetupServicePlan::Install => SetupPluginStore::Service,
        _ => SetupPluginStore::Invoking,
    }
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
        SetupPluginsOutcome::Skipped(_) => {}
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

    fn run_step<'a>(
        &'a mut self,
        step: SetupStep,
        prompter: &'a mut dyn super::SetupPrompter,
    ) -> Self::StepFuture<'a> {
        Box::pin(async move {
            match step {
                SetupStep::InstallRuntime => self.install_runtime().await,
                SetupStep::PruneInactiveRuntimes => self.report_runtime_prune(),
                SetupStep::RecommendPlugins => self.recommend_plugins().await,
                SetupStep::DecideService => self.decide_service(prompter),
                SetupStep::InstallPlugins => self.install_plugins().await,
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
