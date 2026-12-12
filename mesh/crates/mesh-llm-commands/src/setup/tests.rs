use super::{
    SetupEnvironment, SetupGitHubStarPlan, SetupGitHubStarSkipReason, SetupOptions, SetupPlatform,
    SetupRuntimePlan, SetupServicePlan, SetupStep, plan_setup,
};

fn environment(platform: SetupPlatform, interactive: bool) -> SetupEnvironment {
    SetupEnvironment {
        platform,
        interactive,
    }
}

/// Interactive setup with no service flags leaves the service question to
/// the run, after the plugin recommendation.
#[test]
fn interactive_unix_leaves_the_service_question_to_the_run() {
    let options = SetupOptions::default();

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, true)).expect("plan should succeed");

    assert_eq!(plan.runtime, SetupRuntimePlan::InstallAndPrune);
    assert_eq!(plan.service, SetupServicePlan::Ask);
    assert_eq!(plan.github_star, SetupGitHubStarPlan::PromptIfEligible);
    assert_eq!(
        plan.core_steps,
        vec![
            SetupStep::InstallRuntime,
            SetupStep::PruneInactiveRuntimes,
            SetupStep::RecommendPlugins,
            SetupStep::DecideService,
            SetupStep::InstallPlugins,
            SetupStep::InstallService,
        ]
    );
}

#[test]
fn interactive_unix_explicit_no_skips_the_service_entirely() {
    let options = SetupOptions {
        no_service: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::MacOs, true)).expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Skip);
    assert_eq!(
        plan.core_steps,
        vec![
            SetupStep::InstallRuntime,
            SetupStep::PruneInactiveRuntimes,
            SetupStep::RecommendPlugins,
            SetupStep::InstallPlugins,
        ]
    );
}

#[test]
fn non_interactive_unix_never_prompts_and_prints_service_guidance() {
    let options = SetupOptions {
        no_interactive: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, false)).expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::PrintGuidance);
    assert_eq!(
        plan.github_star,
        SetupGitHubStarPlan::Skip(SetupGitHubStarSkipReason::HiddenPrompt),
    );
    assert_eq!(
        plan.core_steps,
        vec![
            SetupStep::InstallRuntime,
            SetupStep::PruneInactiveRuntimes,
            SetupStep::RecommendPlugins,
            SetupStep::InstallPlugins,
            SetupStep::PrintServiceGuidance,
        ]
    );
}

#[test]
fn service_flag_installs_service_without_prompt() {
    let options = SetupOptions {
        service: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, false)).expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Install);
    assert_eq!(
        plan.core_steps,
        vec![
            SetupStep::InstallRuntime,
            SetupStep::PruneInactiveRuntimes,
            SetupStep::RecommendPlugins,
            SetupStep::InstallPlugins,
            SetupStep::InstallService,
        ]
    );
}

#[test]
fn no_service_flag_skips_service_without_prompt() {
    let options = SetupOptions {
        no_service: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, true)).expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Skip);
}

#[test]
fn windows_service_flag_plans_the_service_install() {
    let options = SetupOptions {
        service: true,
        ..SetupOptions::default()
    };

    let plan = plan_setup(options, environment(SetupPlatform::Windows, true))
        .expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Install);
}

/// On Windows the service question also waits for the run, after the
/// plugin recommendation.
#[test]
fn windows_interactive_setup_leaves_the_service_question_to_the_run() {
    let plan = plan_setup(
        SetupOptions::default(),
        environment(SetupPlatform::Windows, true),
    )
    .expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Ask);
    assert!(plan.core_steps.contains(&SetupStep::DecideService));
}

#[test]
fn skip_runtime_omits_install_and_prune_steps() {
    let options = SetupOptions {
        skip_runtime: true,
        service: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, true)).expect("plan should succeed");

    assert_eq!(plan.runtime, SetupRuntimePlan::Skip);
    assert_eq!(
        plan.core_steps,
        vec![
            SetupStep::RecommendPlugins,
            SetupStep::InstallPlugins,
            SetupStep::InstallService,
        ]
    );
}

#[test]
fn yes_skips_core_prompts_and_github_star_prompt() {
    let options = SetupOptions {
        yes: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, true)).expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Install);
    assert_eq!(
        plan.github_star,
        SetupGitHubStarPlan::Skip(SetupGitHubStarSkipReason::AutomaticYes),
    );
}

#[test]
fn yes_and_no_service_keeps_explicit_service_skip_without_prompt() {
    let options = SetupOptions {
        yes: true,
        no_service: true,
        ..SetupOptions::default()
    };

    let plan =
        plan_setup(options, environment(SetupPlatform::Linux, true)).expect("plan should succeed");

    assert_eq!(plan.service, SetupServicePlan::Skip);
    assert_eq!(
        plan.github_star,
        SetupGitHubStarPlan::Skip(SetupGitHubStarSkipReason::AutomaticYes),
    );
    assert_eq!(
        plan.core_steps,
        vec![
            SetupStep::InstallRuntime,
            SetupStep::PruneInactiveRuntimes,
            SetupStep::RecommendPlugins,
            SetupStep::InstallPlugins,
        ]
    );
}

fn plugin_steps(options: SetupOptions, interactive: bool) -> Vec<SetupStep> {
    plan_setup(options, environment(SetupPlatform::Linux, interactive))
        .expect("setup plan")
        .core_steps
}

/// The recommendation and install steps run in every mode; only the
/// undecided interactive plan defers the service question into the run.
#[test]
fn the_default_plugins_install_in_every_mode_and_the_question_defers_only_when_undecided() {
    let base = SetupOptions {
        skip_runtime: true,
        no_service: true,
        ..SetupOptions::default()
    };
    for (options, interactive) in [
        (base, true),
        (base, false),
        (
            SetupOptions {
                no_interactive: true,
                ..base
            },
            true,
        ),
        (SetupOptions { yes: true, ..base }, true),
    ] {
        let steps = plugin_steps(options, interactive);
        assert_eq!(
            steps,
            vec![SetupStep::RecommendPlugins, SetupStep::InstallPlugins],
            "{options:?}"
        );
    }
}

/// Attended interactive setup with no flags asks about the service between
/// the recommendation and the install.
#[test]
fn the_undecided_plan_places_the_service_question_between_plugins() {
    let steps = plugin_steps(SetupOptions::default(), true);
    let recommend = steps
        .iter()
        .position(|step| *step == SetupStep::RecommendPlugins)
        .expect("plugins should be recommended");
    let decide = steps
        .iter()
        .position(|step| *step == SetupStep::DecideService)
        .expect("the service question should be a step");
    let install = steps
        .iter()
        .position(|step| *step == SetupStep::InstallPlugins)
        .expect("plugins should install");
    assert!(recommend < decide, "{steps:?}");
    assert!(decide < install, "{steps:?}");
}

#[test]
fn skip_plugin_install_opts_out_in_every_mode() {
    let base = SetupOptions {
        skip_runtime: true,
        no_service: true,
        skip_plugin_install: true,
        ..SetupOptions::default()
    };
    for (options, interactive) in [
        (base, true),
        (base, false),
        (SetupOptions { yes: true, ..base }, false),
    ] {
        let steps = plugin_steps(options, interactive);
        assert!(steps.is_empty(), "{options:?}");
    }
}

/// `--skip-plugin-install` is only about plugins: an attended run still asks
/// about the background service, which the plan must not leave undecided
/// without a place to ask.
#[test]
fn skip_plugin_install_still_asks_the_service_question_when_attended() {
    let steps = plugin_steps(
        SetupOptions {
            skip_runtime: true,
            skip_plugin_install: true,
            ..SetupOptions::default()
        },
        true,
    );
    assert_eq!(
        steps,
        vec![SetupStep::DecideService, SetupStep::InstallService],
        "the service question must run even with the plugin install skipped"
    );
}

/// Plugins recommend before the service question, install after it, and the
/// service installs last, so its node finds the plugins.
#[test]
fn plugins_recommend_before_and_install_after_the_service_question() {
    let steps = plugin_steps(
        SetupOptions {
            service: true,
            skip_runtime: true,
            ..SetupOptions::default()
        },
        true,
    );
    assert_eq!(
        steps,
        vec![
            SetupStep::RecommendPlugins,
            SetupStep::InstallPlugins,
            SetupStep::InstallService,
        ]
    );
}
