#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SetupPlan {
    pub runtime: SetupRuntimePlan,
    pub plugins: SetupPluginsPlan,
    pub service: SetupServicePlan,
    pub github_star: SetupGitHubStarPlan,
    pub core_steps: Vec<SetupStep>,
}

impl SetupPlan {
    pub fn new(
        runtime: SetupRuntimePlan,
        plugins: SetupPluginsPlan,
        service: SetupServicePlan,
        github_star: SetupGitHubStarPlan,
    ) -> Self {
        let core_steps = build_core_steps(runtime, plugins, service);
        Self {
            runtime,
            plugins,
            service,
            github_star,
            core_steps,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupRuntimePlan {
    InstallAndPrune,
    Skip,
}

/// Whether setup installs the default plugins.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupPluginsPlan {
    InstallDefaults,
    Skip,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupServicePlan {
    /// No decision yet: the question waits until the run, after the plugin
    /// recommendation, and the answer selects the plugin store.
    Ask,
    Install,
    Skip,
    PrintGuidance,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupGitHubStarPlan {
    PromptIfEligible,
    Skip(SetupGitHubStarSkipReason),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupGitHubStarSkipReason {
    AutomaticYes,
    HiddenPrompt,
}

/// Which plugin store setup installs the default set into.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupPluginStore {
    /// The store the invoking environment names (`MESH_LLM_PLUGIN_DIR`).
    Invoking,
    /// The store the service this setup installs and starts reads: its
    /// `service.env` decides, not the invoking shell.
    Service,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupStep {
    InstallRuntime,
    PruneInactiveRuntimes,
    /// Non-fatal: the action reports a failure and setup carries on.
    /// Show what the default plugins do and, attended, pick from one
    /// multi-select. Nothing installs here: the store the plugins land in is
    /// only known once the service question is answered, so the install is
    /// its own later step.
    RecommendPlugins,
    /// Ask about the background service, when the plan left it undecided so
    /// the question could follow the plugin recommendation.
    DecideService,
    /// Install the plugins the recommendation kept, into the store the
    /// service decision selected, so a node the service starts finds them.
    InstallPlugins,
    InstallService,
    PrintServiceGuidance,
}

fn build_core_steps(
    runtime: SetupRuntimePlan,
    plugins: SetupPluginsPlan,
    service: SetupServicePlan,
) -> Vec<SetupStep> {
    let mut steps = Vec::new();
    if matches!(runtime, SetupRuntimePlan::InstallAndPrune) {
        steps.push(SetupStep::InstallRuntime);
        steps.push(SetupStep::PruneInactiveRuntimes);
    }
    // Recommend before the service question, because that is the order the
    // operator answers in; install after it, because the answer selects the
    // store the plugins land in — before the service starts, so its node
    // already finds them.
    if matches!(plugins, SetupPluginsPlan::InstallDefaults) {
        steps.push(SetupStep::RecommendPlugins);
    }
    let install_plugins = matches!(plugins, SetupPluginsPlan::InstallDefaults);
    match service {
        SetupServicePlan::Ask => {
            // Ask whether or not plugins install: with --skip-plugin-install
            // the service plan would otherwise stay `Ask`, no DecideService
            // step would run, and the service step would silently skip the
            // question the operator must still be shown.
            steps.push(SetupStep::DecideService);
            if install_plugins {
                steps.push(SetupStep::InstallPlugins);
            }
            steps.push(SetupStep::InstallService);
        }
        SetupServicePlan::Install => {
            if install_plugins {
                steps.push(SetupStep::InstallPlugins);
            }
            steps.push(SetupStep::InstallService);
        }
        SetupServicePlan::Skip => {
            if install_plugins {
                steps.push(SetupStep::InstallPlugins);
            }
        }
        SetupServicePlan::PrintGuidance => {
            if install_plugins {
                steps.push(SetupStep::InstallPlugins);
            }
            steps.push(SetupStep::PrintServiceGuidance);
        }
    }
    steps
}
