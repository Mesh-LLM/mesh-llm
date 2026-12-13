use super::{
    SetupEnvironment, SetupGitHubStarPlan, SetupGitHubStarSkipReason, SetupOptions, SetupPlan,
    SetupPlatform, SetupPluginsPlan, SetupRuntimePlan, SetupServicePlan,
};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SetupPlanError {
    ConflictingServiceFlags,
    UnsupportedService { platform: SetupPlatform },
}

impl Display for SetupPlanError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConflictingServiceFlags => {
                f.write_str("setup received both --service and --no-service")
            }
            Self::UnsupportedService { platform } => write!(
                f,
                "setup cannot install the background service on {}",
                platform.display_name()
            ),
        }
    }
}

impl Error for SetupPlanError {}

pub fn plan_setup(
    options: SetupOptions,
    environment: SetupEnvironment,
) -> Result<SetupPlan, SetupPlanError> {
    if options.service && options.no_service {
        return Err(SetupPlanError::ConflictingServiceFlags);
    }

    if options.service && !environment.platform.supports_service() {
        return Err(SetupPlanError::UnsupportedService {
            platform: environment.platform,
        });
    }

    let runtime = if options.skip_runtime {
        SetupRuntimePlan::Skip
    } else {
        SetupRuntimePlan::InstallAndPrune
    };
    // Setup recommends the default plugins in every mode and installs what an
    // interactive operator keeps (all of them unattended); the picker itself
    // runs during the run, after the runtime steps. `--skip-plugin-install`
    // is the opt-out and does not touch the service question.
    let plugins = if options.skip_plugin_install {
        SetupPluginsPlan::Skip
    } else {
        SetupPluginsPlan::InstallDefaults
    };
    let service = plan_service(options, environment);
    let github_star = plan_github_star(options, environment);
    Ok(SetupPlan::new(runtime, plugins, service, github_star))
}

/// Decide what setup does about the background service without asking:
/// the question is asked during the run, after the plugin recommendation,
/// so the plugins land in the store the answer selects.
fn plan_service(options: SetupOptions, environment: SetupEnvironment) -> SetupServicePlan {
    if !environment.platform.supports_service() || options.no_service {
        return SetupServicePlan::Skip;
    }

    if options.service || options.yes {
        return SetupServicePlan::Install;
    }

    if !environment.prompts_visible(options) {
        return SetupServicePlan::PrintGuidance;
    }

    SetupServicePlan::Ask
}

fn plan_github_star(options: SetupOptions, environment: SetupEnvironment) -> SetupGitHubStarPlan {
    if options.yes {
        return SetupGitHubStarPlan::Skip(SetupGitHubStarSkipReason::AutomaticYes);
    }

    if environment.prompts_visible(options) {
        SetupGitHubStarPlan::PromptIfEligible
    } else {
        SetupGitHubStarPlan::Skip(SetupGitHubStarSkipReason::HiddenPrompt)
    }
}
