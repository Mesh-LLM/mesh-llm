use std::{
    collections::{BTreeSet, HashSet},
    fs, io,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

const MARKER_FILE: &str = ".mesh-llm-skill.json";

/// The most files and folders the links of one skill may lead to. A skill is a
/// few documents and scripts, seldom over a hundred files; a few links to
/// linked folders can stand for millions.
const MAX_LINKED_ENTRIES: usize = 10_000;

/// The most bytes the links of one skill may lead to. Skills take kilobytes,
/// but a link may lead to the plugin's executable.
const MAX_LINKED_BYTES: u64 = 1024 * 1024 * 1024;

/// The most folders linked content may be nested in. Deleting a copy takes an
/// open file for each folder on the way down, and macOS allows a process 256.
const MAX_LINK_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SkillAgent {
    Global,
    Goose,
    Pi,
    Codex,
    Opencode,
    Claude,
}

impl SkillAgent {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Goose => "goose",
            Self::Pi => "pi",
            Self::Codex => "codex",
            Self::Opencode => "opencode",
            Self::Claude => "claude",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct SkillTarget {
    pub agent: SkillAgent,
    pub root: PathBuf,
    pub detected: bool,
    pub detection_reason: Option<String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct SkillPackage {
    pub provider_name: String,
    pub provider_version: String,
    pub name: String,
    pub source_dir: PathBuf,
    /// The provider's own folder. A skill may link to anything inside it.
    pub provider_root: PathBuf,
}

#[derive(Clone, Debug)]
pub struct SkillInstallOptions {
    pub home_dir: PathBuf,
    pub agents: Vec<SkillAgent>,
    pub detected_only: bool,
    pub dry_run: bool,
    pub force: bool,
}

impl SkillInstallOptions {
    pub fn from_env() -> Result<Self> {
        let home_dir = dirs::home_dir().context("Cannot determine home directory")?;
        Ok(Self {
            home_dir,
            agents: Vec::new(),
            detected_only: true,
            dry_run: false,
            force: false,
        })
    }

    pub fn for_agent(agent: SkillAgent) -> Result<Self> {
        let mut options = Self::from_env()?;
        options.agents = vec![agent];
        Ok(options)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct SkillInstallReport {
    pub available_skills: usize,
    pub targets: Vec<SkillTarget>,
    pub actions: Vec<SkillInstallAction>,
    /// Skills a provider offers that were left out, with the reason.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<SkippedSkill>,
    /// Skills with links that can't be copied, with the reason. This describes
    /// the plugin's folder: a target that isn't written keeps what it has.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub incomplete: Vec<SkippedSkill>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct SkippedSkill {
    pub provider_name: String,
    pub skill_name: String,
    pub reason: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct SkillInstallAction {
    pub agent: SkillAgent,
    pub skill_name: String,
    pub provider_name: String,
    pub source_dir: PathBuf,
    pub destination_dir: PathBuf,
    pub status: SkillInstallStatus,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SkillInstallStatus {
    Installed,
    Updated,
    Unchanged,
    WouldInstall,
    WouldUpdate,
    WouldSkipConflict,
    SkippedConflict,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct ManagedSkillMarker {
    source_provider: String,
    source_skill: String,
    provider_version: String,
    /// The links this copy lacks, by their path in the skill. An empty path
    /// stands for all of them: older hosts left every link out.
    #[serde(default = "every_link")]
    links_left_out: BTreeSet<String>,
}

fn every_link() -> BTreeSet<String> {
    BTreeSet::from([String::new()])
}

impl ManagedSkillMarker {
    fn is_same_skill(&self, other: &Self) -> bool {
        self.source_provider == other.source_provider && self.source_skill == other.source_skill
    }

    /// What a copy with this marker had to leave out and `plan`, which has the
    /// marker `now`, can copy. Links it once had, or that are new in the same
    /// provider version, don't count.
    fn additions<'a>(&self, now: &Self, plan: &'a SkillPlan) -> Vec<&'a Path> {
        let repaired = &self.links_left_out - &now.links_left_out;
        let was_left_out = |copy: &&PlannedCopy| {
            if repaired.contains("") {
                return copy.linked;
            }
            // shortcut: names that aren't UTF-8 can look alike here, which at
            // worst brings back a file the user deleted.
            repaired.contains(copy.path_in_skill.to_string_lossy().as_ref())
        };
        let copies = plan.copies.iter().filter(was_left_out);
        copies.map(|copy| copy.path_in_skill.as_path()).collect()
    }
}

/// Whether the folder of `path` exists and no link leads to it, for a `path`
/// that starts with a canonical one.
fn is_in_real_folder(path: &Path) -> bool {
    let folder = path.parent();
    folder.is_some_and(|folder| folder.canonicalize().is_ok_and(|now| now == folder))
}

pub fn install_skills(
    skills: &[SkillPackage],
    options: &SkillInstallOptions,
) -> Result<SkillInstallReport> {
    let targets = resolve_targets(options);
    let mut available = Vec::new();
    let mut skipped = Vec::new();
    let mut incomplete = Vec::new();
    for skill in skills {
        let report = |reason| SkippedSkill {
            provider_name: skill.provider_name.clone(),
            skill_name: skill.name.clone(),
            reason,
        };
        match SkillPlan::new(skill) {
            Ok(plan) => {
                incomplete.extend(plan.left_out_summary().map(report));
                available.push((skill, plan));
            }
            Err(error) => skipped.push(report(format!("{error:#}"))),
        }
    }

    let mut results = Vec::new();
    for target in &targets {
        for (skill, plan) in &available {
            results.push(install_skill_to_target(skill, plan, target, options));
        }
    }
    // Only now: a skill that can't be installed must not hold up the others.
    let actions = results.into_iter().collect::<Result<_>>()?;

    Ok(SkillInstallReport {
        available_skills: available.len(),
        targets,
        actions,
        skipped,
        incomplete,
    })
}

/// What the copies of one skill hold, decided once for all targets.
struct SkillPlan {
    provider_root: PathBuf,
    /// Folders come before what they hold.
    copies: Vec<PlannedCopy>,
    /// What links lead to but is not copied, by its path in the skill, and
    /// why. An empty path stands for all of it.
    left_out: Vec<(PathBuf, String)>,
    /// The folders the current entry was reached through.
    open: Vec<PathBuf>,
    linked_entries: usize,
    linked_bytes: u64,
}

struct PlannedCopy {
    /// The canonical path, so a link that changes after its check isn't
    /// followed again.
    source: PathBuf,
    path_in_skill: PathBuf,
    is_dir: bool,
    /// A link led here.
    linked: bool,
}

impl PlannedCopy {
    /// Whether `source` is still a file in the folder it was checked in. Only
    /// the folder is resolved, so a hard link can't come back as another path.
    fn is_in_place(&self) -> bool {
        let now = self.source.symlink_metadata();
        now.is_ok_and(|now| now.is_file()) && is_in_real_folder(&self.source)
    }
}

impl SkillPlan {
    /// Fails if the skill's own folder or its `SKILL.md` can't be copied.
    fn new(skill: &SkillPackage) -> Result<Self> {
        let source = &skill.source_dir;
        // `skills` itself, or the skill's folder in it, may be a link.
        let linked = source
            .ancestors()
            .take_while(|folder| *folder != skill.provider_root)
            .any(Path::is_symlink);
        let mut plan = Self {
            provider_root: skill
                .provider_root
                .canonicalize()
                .context("open the plugin's folder")?,
            copies: Vec::new(),
            left_out: Vec::new(),
            open: Vec::new(),
            linked_entries: usize::from(linked),
            linked_bytes: 0,
        };
        let real = plan.resolve(source)?;
        plan.add_folder(real, Path::new(""), linked)?;
        if plan.is_over_limit() {
            // Which links fit would depend on the order folders list them in.
            plan.copies.retain(|copy| !copy.linked);
            plan.left_out = vec![(
                PathBuf::new(),
                format!(
                    "its links lead to more than {MAX_LINKED_ENTRIES} files and folders or \
                     more than {} MiB",
                    MAX_LINKED_BYTES / (1024 * 1024)
                ),
            )];
        }

        // The name as the folder lists it: a file system that ignores case also
        // finds `skill.md` as `SKILL.md`.
        let listed_name = fs::read_dir(source)?
            .filter_map(|entry| Some(entry.ok()?.file_name()))
            .filter(|name| name.eq_ignore_ascii_case("SKILL.md"))
            .max_by_key(|name| name == "SKILL.md");
        let skill_file = Path::new(listed_name.as_deref().unwrap_or("SKILL.md".as_ref()));
        let Some(index) = plan
            .copies
            .iter()
            .position(|copy| copy.path_in_skill == skill_file && !copy.is_dir)
        else {
            let left_out = plan
                .left_out
                .iter()
                .find(|(path, _)| skill_file.starts_with(path));
            bail!(
                "{}",
                left_out.map_or("SKILL.md is not a file", |(_, reason)| reason)
            );
        };
        // Where a target ignores case, two names can be one file, and the last
        // copy wins: the plugin's own files over linked ones, and this file
        // over all.
        let skill_file = plan.copies.remove(index);
        plan.copies.sort_by_key(|copy| (!copy.is_dir, !copy.linked));
        plan.copies.push(skill_file);
        Ok(plan)
    }

    /// Plan a folder, whose canonical path is `real`, and what it holds.
    fn add_folder(&mut self, real: PathBuf, path_in_skill: &Path, linked: bool) -> Result<()> {
        self.add_copy(&real, path_in_skill, true, linked);
        // Read before going deeper, and without keeping an entry, which would
        // keep its folder open.
        let mut entries = Vec::new();
        for entry in
            fs::read_dir(&real).with_context(|| format!("read directory {}", real.display()))?
        {
            if linked && self.is_over_limit() {
                break;
            }
            let entry = entry.with_context(|| format!("read entry in {}", real.display()))?;
            let file_type = entry
                .file_type()
                .with_context(|| format!("read file type for {}", entry.path().display()))?;
            // Counted here, so the limit also holds for what waits in memory.
            self.linked_entries += usize::from(linked || file_type.is_symlink());
            entries.push((entry.file_name(), file_type));
        }
        self.open.push(real.clone());
        for (name, file_type) in entries {
            self.add_entry(
                real.join(&name),
                path_in_skill.join(&name),
                file_type,
                linked,
            )?;
        }
        self.open.pop();
        Ok(())
    }

    /// Plan one entry of a folder. Pipes and sockets are left out unopened:
    /// opening one can block, and a running plugin may keep one in its folder.
    fn add_entry(
        &mut self,
        path: PathBuf,
        path_in_skill: PathBuf,
        mut file_type: fs::FileType,
        linked: bool,
    ) -> Result<()> {
        let is_link = file_type.is_symlink();
        let linked = linked || is_link;
        if linked && self.is_over_limit() {
            return Ok(());
        }
        let mut real = path.clone();
        if is_link {
            match self.resolve(&path) {
                Ok(target) => real = target,
                Err(error) => {
                    self.left_out.push((path_in_skill, format!("{error:#}")));
                    return Ok(());
                }
            }
        }
        if linked {
            let metadata = fs::metadata(&real)
                .with_context(|| format!("read file type for {}", real.display()))?;
            file_type = metadata.file_type();
            if file_type.is_file() {
                self.linked_bytes += metadata.len();
            }
        }
        if file_type.is_dir() && linked && self.open.len() > MAX_LINK_DEPTH {
            let reason = format!(
                "{} is reached through more than {MAX_LINK_DEPTH} folders",
                path.display()
            );
            self.left_out.push((path_in_skill, reason));
        } else if file_type.is_dir() {
            self.add_folder(real, &path_in_skill, linked)?;
        } else if file_type.is_file() {
            self.add_copy(&real, &path_in_skill, false, linked);
        } else if is_link {
            let reason = format!("{} leads to neither a file nor a folder", path.display());
            self.left_out.push((path_in_skill, reason));
        }
        Ok(())
    }

    fn add_copy(&mut self, source: &Path, path_in_skill: &Path, is_dir: bool, linked: bool) {
        self.copies.push(PlannedCopy {
            source: source.to_path_buf(),
            path_in_skill: path_in_skill.to_path_buf(),
            is_dir,
            linked,
        });
    }

    /// Where `path` leads, unless that is outside the provider's folder or a
    /// folder `path` is in.
    fn resolve(&self, path: &Path) -> Result<PathBuf> {
        let real = path
            .canonicalize()
            .with_context(|| format!("{} does not resolve", path.display()))?;
        ensure!(
            real.starts_with(&self.provider_root),
            "{} leads outside the plugin's folder",
            path.display()
        );
        ensure!(
            !self.open.contains(&real),
            "{} leads back to a folder it is in",
            path.display()
        );
        Ok(real)
    }

    fn is_over_limit(&self) -> bool {
        self.linked_entries > MAX_LINKED_ENTRIES || self.linked_bytes > MAX_LINKED_BYTES
    }

    fn left_out_summary(&self) -> Option<String> {
        let (_, reason) = self.left_out.iter().min()?;
        Some(match self.left_out.len() - 1 {
            0 => reason.clone(),
            1 => format!("{reason}, and 1 more link"),
            more => format!("{reason}, and {more} more links"),
        })
    }

    fn copy_to(&self, destination_dir: &Path) -> Result<()> {
        for copy in &self.copies {
            let destination = destination_dir.join(&copy.path_in_skill);
            if copy.is_dir {
                fs::create_dir_all(&destination)
                    .with_context(|| format!("create directory {}", destination.display()))?;
            } else {
                // A target is written long after the check, once for each agent.
                ensure!(
                    copy.is_in_place(),
                    "{} changed while the skill was being installed; retry",
                    copy.source.display()
                );
                fs::copy(&copy.source, &destination).with_context(|| {
                    format!(
                        "copy skill file {} to {}",
                        copy.source.display(),
                        destination.display()
                    )
                })?;
            }
        }
        Ok(())
    }
}

pub fn resolve_targets(options: &SkillInstallOptions) -> Vec<SkillTarget> {
    let agents = if options.agents.is_empty() {
        vec![
            SkillAgent::Global,
            SkillAgent::Goose,
            SkillAgent::Pi,
            SkillAgent::Codex,
            SkillAgent::Opencode,
            SkillAgent::Claude,
        ]
    } else {
        options.agents.clone()
    };

    let mut targets = agents
        .into_iter()
        .map(|agent| skill_target(agent, &options.home_dir))
        .filter(|target| !options.detected_only || target.detected)
        .collect::<Vec<_>>();
    deduplicate_targets_by_root(&mut targets);
    targets.sort_by(|left, right| {
        skill_agent_sort_rank(left.agent)
            .cmp(&skill_agent_sort_rank(right.agent))
            .then(left.agent.as_str().cmp(right.agent.as_str()))
    });
    targets
}

fn deduplicate_targets_by_root(targets: &mut Vec<SkillTarget>) {
    let mut seen = HashSet::new();
    targets.retain(|target| seen.insert(target.root.clone()));
}

fn skill_agent_sort_rank(agent: SkillAgent) -> usize {
    match agent {
        SkillAgent::Global => 0,
        SkillAgent::Claude => 1,
        SkillAgent::Codex => 2,
        SkillAgent::Goose => 3,
        SkillAgent::Opencode => 4,
        SkillAgent::Pi => 5,
    }
}

pub fn is_valid_skill_name(value: &str) -> bool {
    let mut previous_hyphen = false;
    if value.is_empty() || value.len() > 64 || value.starts_with('-') || value.ends_with('-') {
        return false;
    }
    for ch in value.chars() {
        let valid = ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-';
        if !valid || (ch == '-' && previous_hyphen) {
            return false;
        }
        previous_hyphen = ch == '-';
    }
    true
}

fn install_skill_to_target(
    skill: &SkillPackage,
    plan: &SkillPlan,
    target: &SkillTarget,
    options: &SkillInstallOptions,
) -> Result<SkillInstallAction> {
    let destination_dir = target.root.join(&skill.name);
    let marker = ManagedSkillMarker {
        source_provider: skill.provider_name.clone(),
        source_skill: skill.name.clone(),
        provider_version: skill.provider_version.clone(),
        links_left_out: plan
            .left_out
            .iter()
            .map(|(path, _)| path.to_string_lossy().into_owned())
            .collect(),
    };
    let existing_marker = read_marker(&destination_dir)?;
    // Its user may have edited a copy of this version, so it only gets what it
    // lacks, and nothing if they put a link in its place.
    let additions = existing_marker
        .as_ref()
        .filter(|existing| {
            !options.force
                && existing.is_same_skill(&marker)
                && existing.provider_version == marker.provider_version
        })
        .map(|existing| {
            if destination_dir.is_symlink() {
                return Vec::new();
            }
            existing.additions(&marker, plan)
        });
    let status = classify_install(
        &destination_dir,
        existing_marker.as_ref(),
        &marker,
        additions.as_deref(),
        options,
    );

    if !options.dry_run {
        match status {
            SkillInstallStatus::Installed | SkillInstallStatus::Updated => match additions {
                Some(additions) => extend_skill_dir(plan, &destination_dir, &marker, &additions)?,
                None => replace_skill_dir(plan, &destination_dir, &marker)?,
            },
            SkillInstallStatus::SkippedConflict | SkillInstallStatus::Unchanged => {}
            SkillInstallStatus::WouldInstall
            | SkillInstallStatus::WouldUpdate
            | SkillInstallStatus::WouldSkipConflict => unreachable!("dry-run status in live run"),
        }
    }

    Ok(SkillInstallAction {
        agent: target.agent,
        skill_name: skill.name.clone(),
        provider_name: skill.provider_name.clone(),
        source_dir: skill.source_dir.clone(),
        destination_dir,
        status,
    })
}

fn classify_install(
    destination_dir: &Path,
    existing_marker: Option<&ManagedSkillMarker>,
    marker: &ManagedSkillMarker,
    additions: Option<&[&Path]>,
    options: &SkillInstallOptions,
) -> SkillInstallStatus {
    if !destination_dir.exists() {
        return if options.dry_run {
            SkillInstallStatus::WouldInstall
        } else {
            SkillInstallStatus::Installed
        };
    }
    if additions.is_some_and(<[_]>::is_empty) {
        return SkillInstallStatus::Unchanged;
    }
    let is_ours = existing_marker.is_some_and(|existing| existing.is_same_skill(marker));
    if is_ours || (existing_marker.is_none() && options.force) {
        return if options.dry_run {
            SkillInstallStatus::WouldUpdate
        } else {
            SkillInstallStatus::Updated
        };
    }
    if options.dry_run {
        SkillInstallStatus::WouldSkipConflict
    } else {
        SkillInstallStatus::SkippedConflict
    }
}

/// Write a complete copy beside `destination_dir`, and return its folder.
fn stage_skill_dir(
    plan: &SkillPlan,
    destination_dir: &Path,
    marker: &ManagedSkillMarker,
) -> Result<PathBuf> {
    let parent = destination_dir.parent().with_context(|| {
        format!(
            "skill destination has no parent: {}",
            destination_dir.display()
        )
    })?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create skills directory {}", parent.display()))?;
    let temp_dir = parent.join(format!(
        ".mesh-llm-skill-{}-{}",
        std::process::id(),
        marker.source_skill
    ));
    if temp_dir.exists() {
        fs::remove_dir_all(&temp_dir)
            .with_context(|| format!("remove stale temporary skill dir {}", temp_dir.display()))?;
    }
    let copied = plan
        .copy_to(&temp_dir)
        .and_then(|()| write_marker(&temp_dir, marker));
    if copied.is_err() {
        let _ = fs::remove_dir_all(&temp_dir);
    }
    copied.map(|()| temp_dir)
}

/// Add those of `additions` to the copy in `destination_dir` that it still
/// lacks, and leave the rest of it alone. The marker comes last, so the next
/// run completes one that stops here.
fn extend_skill_dir(
    plan: &SkillPlan,
    destination_dir: &Path,
    marker: &ManagedSkillMarker,
    additions: &[&Path],
) -> Result<()> {
    let destination_dir = &destination_dir
        .canonicalize()
        .with_context(|| format!("open skill {}", destination_dir.display()))?;
    let temp_dir = stage_skill_dir(plan, destination_dir, marker)?;
    let is_vacant = |path: &&Path| {
        let destination = destination_dir.join(path);
        destination.symlink_metadata().is_err() && is_in_real_folder(&destination)
    };
    // Each is only checked right before it is moved: something may have been
    // put there since, also by the move before.
    let mut vacant = additions.iter().copied().filter(is_vacant);
    let added = vacant.try_for_each(|path| {
        let destination = destination_dir.join(path);
        add_if_vacant(&temp_dir.join(path), &destination)
            .with_context(|| format!("add {}", destination.display()))
    });
    let added = added.and_then(|()| {
        let marker_path = destination_dir.join(MARKER_FILE);
        fs::rename(temp_dir.join(MARKER_FILE), &marker_path)
            .with_context(|| format!("update skill marker {}", marker_path.display()))
    });
    let _ = fs::remove_dir_all(&temp_dir);
    added
}

/// Put the staged file or folder at `destination`, unless a file was created
/// there since the last check: a hard link never replaces one, a rename does.
fn add_if_vacant(staged: &Path, destination: &Path) -> io::Result<()> {
    match fs::hard_link(staged, destination) {
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        // shortcut: folders and some file systems have no hard links. On such a
        // file system, a file created since the check is still replaced.
        Err(_) => fs::rename(staged, destination),
        Ok(()) => Ok(()),
    }
}

fn replace_skill_dir(
    plan: &SkillPlan,
    destination_dir: &Path,
    marker: &ManagedSkillMarker,
) -> Result<()> {
    let temp_dir = stage_skill_dir(plan, destination_dir, marker)?;
    if destination_dir.exists() {
        fs::remove_dir_all(destination_dir)
            .with_context(|| format!("remove previous skill {}", destination_dir.display()))?;
    }
    fs::rename(&temp_dir, destination_dir).with_context(|| {
        format!(
            "install skill {} to {}",
            marker.source_skill,
            destination_dir.display()
        )
    })?;
    Ok(())
}

fn read_marker(skill_dir: &Path) -> Result<Option<ManagedSkillMarker>> {
    let marker_path = skill_dir.join(MARKER_FILE);
    if !marker_path.exists() {
        return Ok(None);
    }
    let bytes = fs::read(&marker_path)
        .with_context(|| format!("read skill marker {}", marker_path.display()))?;
    Ok(Some(serde_json::from_slice(&bytes).with_context(|| {
        format!("parse skill marker {}", marker_path.display())
    })?))
}

fn write_marker(skill_dir: &Path, marker: &ManagedSkillMarker) -> Result<()> {
    let marker_path = skill_dir.join(MARKER_FILE);
    fs::write(&marker_path, serde_json::to_vec_pretty(marker)?)
        .with_context(|| format!("write skill marker {}", marker_path.display()))?;
    Ok(())
}

fn skill_target(agent: SkillAgent, home_dir: &Path) -> SkillTarget {
    let (root, config_dir) = match agent {
        SkillAgent::Global => (home_dir.join(".agents").join("skills"), None),
        SkillAgent::Goose => (
            home_dir.join(".agents").join("skills"),
            Some(home_dir.join(".config").join("goose")),
        ),
        SkillAgent::Pi => (
            home_dir.join(".pi").join("agent").join("skills"),
            Some(home_dir.join(".pi").join("agent")),
        ),
        SkillAgent::Codex => (
            home_dir.join(".agents").join("skills"),
            Some(home_dir.join(".codex")),
        ),
        SkillAgent::Opencode => (
            home_dir.join(".config").join("opencode").join("skills"),
            Some(home_dir.join(".config").join("opencode")),
        ),
        SkillAgent::Claude => (
            home_dir.join(".claude").join("skills"),
            Some(home_dir.join(".claude")),
        ),
    };
    let config_detected = config_dir.as_ref().is_some_and(|dir| dir.exists());
    let root_detected = root.exists();
    let detected = config_detected || root_detected;
    let detection_reason = if config_detected {
        config_dir.map(|dir| format!("found {}", dir.display()))
    } else if root_detected {
        Some(format!("found {}", root.display()))
    } else {
        None
    };

    SkillTarget {
        agent,
        root,
        detected,
        detection_reason,
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    fn skill(name: &str, source_dir: PathBuf) -> SkillPackage {
        SkillPackage {
            provider_name: "demo".to_string(),
            provider_version: "v1.0.0".to_string(),
            name: name.to_string(),
            provider_root: source_dir.clone(),
            source_dir,
        }
    }

    fn write_skill(root: &Path, name: &str) -> PathBuf {
        let skill_dir = root.join(name);
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            format!("---\nname: {name}\ndescription: Demo skill\n---\n"),
        )
        .unwrap();
        skill_dir
    }

    /// Install `source_dir` as the skill `demo-skill` for one agent.
    fn install(temp: &TempDir, source_dir: &Path, dry_run: bool) -> SkillInstallReport {
        install_package(temp, skill("demo-skill", source_dir.to_path_buf()), dry_run)
    }

    fn install_package(temp: &TempDir, skill: SkillPackage, dry_run: bool) -> SkillInstallReport {
        install_skills(&[skill], &options(temp, dry_run)).unwrap()
    }

    fn options(temp: &TempDir, dry_run: bool) -> SkillInstallOptions {
        SkillInstallOptions {
            home_dir: temp.path().join("home"),
            agents: vec![SkillAgent::Global],
            detected_only: false,
            dry_run,
            force: false,
        }
    }

    #[cfg(unix)]
    fn assert_skipped(report: &SkillInstallReport, reason: &str) {
        assert_eq!(report.actions, []);
        assert_eq!(report.skipped.len(), 1);
        assert!(report.skipped[0].reason.contains(reason), "{report:?}");
    }

    fn marker() -> ManagedSkillMarker {
        ManagedSkillMarker {
            source_provider: "demo".to_string(),
            source_skill: "demo-skill".to_string(),
            provider_version: "v1.0.0".to_string(),
            links_left_out: BTreeSet::new(),
        }
    }

    /// Leave the marker that a host from before links were followed wrote.
    fn write_old_marker(installed: &Path) {
        fs::write(
            installed.join(MARKER_FILE),
            r#"{"source_provider":"demo","source_skill":"demo-skill","provider_version":"v1.0.0"}"#,
        )
        .unwrap();
    }

    /// The skill is installed, but without links for `reason`.
    #[cfg(unix)]
    fn assert_incomplete(report: &SkillInstallReport, reason: &str) {
        assert_eq!(report.skipped, []);
        assert_eq!(report.actions.len(), 1);
        assert_eq!(report.incomplete.len(), 1, "{report:?}");
        assert!(report.incomplete[0].reason.contains(reason), "{report:?}");
    }

    #[cfg(unix)]
    #[test]
    fn unusable_links_are_left_out_and_the_rest_is_installed() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        // A plugin with a root SKILL.md, and what it made in its own folder.
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        fs::create_dir_all(source_dir.join(".venv/bin")).unwrap();
        fs::write(source_dir.join(".venv/bin/tool"), "tool").unwrap();
        symlink(temp.path(), source_dir.join(".venv/bin/python")).unwrap();
        symlink("missing", source_dir.join("broken")).unwrap();
        symlink("..", source_dir.join(".venv/up")).unwrap();

        let report = install(&temp, &source_dir, false);

        assert_incomplete(&report, ".venv/bin/python leads outside");
        assert!(report.incomplete[0].reason.ends_with("and 2 more links"));
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        assert!(installed.join("SKILL.md").is_file());
        assert!(installed.join(".venv/bin/tool").is_file());
        for link in [".venv/bin/python", ".venv/up", "broken"] {
            assert!(installed.join(link).symlink_metadata().is_err(), "{link}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn links_that_multiply_a_skill_do_not_hang_the_installer() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        // Each folder holds the next one twice, deeper than the system follows.
        for level in 0..60 {
            let folder = source_dir.join(level.to_string());
            fs::create_dir(&folder).unwrap();
            for link in ["a", "b"] {
                symlink(format!("../{}", level + 1), folder.join(link)).unwrap();
            }
        }
        fs::create_dir(source_dir.join("60")).unwrap();

        let report = install(&temp, &source_dir, false);

        assert_incomplete(&report, "10000 files and folders");
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        assert!(installed.join("59").is_dir());
        assert_eq!(fs::read_dir(installed.join("59")).unwrap().count(), 0);
    }

    #[test]
    fn only_what_links_lead_to_counts_toward_the_limits() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        // A sparse file: it takes no space.
        fs::File::create(source_dir.join("data"))
            .unwrap()
            .set_len(MAX_LINKED_BYTES + 1)
            .unwrap();
        fs::create_dir(source_dir.join("node_modules")).unwrap();
        for file in 0..=MAX_LINKED_ENTRIES {
            fs::write(source_dir.join(format!("node_modules/{file}")), "").unwrap();
        }

        let report = install(&temp, &source_dir, true);
        assert_eq!(report.skipped, []);
        assert_eq!(report.incomplete, []);
        assert_eq!(report.actions[0].status, SkillInstallStatus::WouldInstall);

        #[cfg(unix)]
        {
            let link = source_dir.join("linked");
            std::os::unix::fs::symlink("data", &link).unwrap();
            assert_incomplete(&install(&temp, &source_dir, true), "1024 MiB");

            // A linked folder is only read up to the limit.
            fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink("node_modules", &link).unwrap();
            let plan = SkillPlan::new(&skill("demo-skill", source_dir)).unwrap();
            assert_eq!(plan.linked_entries, MAX_LINKED_ENTRIES + 1);
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_from_before_links_were_followed_gets_what_it_lacks_and_keeps_its_edits() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        fs::create_dir(source_dir.join("docs")).unwrap();
        fs::write(source_dir.join("docs/guide.md"), "guide").unwrap();
        symlink("../SKILL.md", source_dir.join("docs/notes.md")).unwrap();
        symlink("docs", source_dir.join("references")).unwrap();
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        // As an older host and then its user left it.
        fs::create_dir_all(installed.join("docs")).unwrap();
        fs::write(installed.join("SKILL.md"), "edited").unwrap();
        fs::write(installed.join("own.md"), "own").unwrap();
        write_old_marker(&installed);

        let report = install(&temp, &source_dir, false);
        assert_eq!(report.actions[0].status, SkillInstallStatus::Updated);
        for (file, expected) in [("SKILL.md", "edited"), ("own.md", "own")] {
            let content = fs::read_to_string(installed.join(file));
            assert_eq!(content.ok().as_deref(), Some(expected), "{file}");
        }
        for file in [
            "docs/notes.md",
            "references/guide.md",
            "references/notes.md",
        ] {
            assert!(installed.join(file).is_file(), "{file}");
        }
        // Its user deleted this one, and no link led to it.
        assert!(!installed.join("docs/guide.md").exists());
        let skills_root = installed.parent().unwrap();
        assert_eq!(fs::read_dir(skills_root).unwrap().count(), 1);

        // If that stopped before the marker, the next run writes it, and what
        // the user deletes after that doesn't come back.
        write_old_marker(&installed);
        install(&temp, &source_dir, false);
        fs::remove_file(installed.join("docs/notes.md")).unwrap();
        let report = install(&temp, &source_dir, false);
        assert_eq!(report.actions[0].status, SkillInstallStatus::Unchanged);
        assert!(!installed.join("docs/notes.md").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_not_added_where_the_user_put_something() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        for folder in ["docs", "moved"] {
            fs::create_dir(source_dir.join(folder)).unwrap();
            fs::write(source_dir.join(folder).join("guide.md"), "guide").unwrap();
        }
        for (target, link) in [
            ("SKILL.md", "notes.md"),
            ("SKILL.md", "dangling"),
            ("docs", "references"),
            ("../SKILL.md", "moved/notes.md"),
            ("SKILL.md", "new.md"),
        ] {
            symlink(target, source_dir.join(link)).unwrap();
        }
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        let outside = temp.path().join("outside");
        fs::create_dir_all(&installed).unwrap();
        fs::create_dir(&outside).unwrap();
        fs::write(installed.join("SKILL.md"), "edited").unwrap();
        fs::write(installed.join("notes.md"), "own").unwrap();
        symlink("missing", installed.join("dangling")).unwrap();
        for folder in ["references", "moved"] {
            symlink(&outside, installed.join(folder)).unwrap();
        }
        write_old_marker(&installed);

        let report = install(&temp, &source_dir, false);

        assert_eq!(report.actions[0].status, SkillInstallStatus::Updated);
        assert!(installed.join("new.md").is_file());
        for (file, expected) in [("SKILL.md", "edited"), ("notes.md", "own")] {
            let content = fs::read_to_string(installed.join(file)).unwrap();
            assert_eq!(content, expected, "{file}");
        }
        for link in ["dangling", "references", "moved"] {
            assert!(installed.join(link).is_symlink(), "{link}");
        }
        assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);

        // The same goes for a link in place of the whole skill.
        let elsewhere = temp.path().join("elsewhere");
        fs::rename(&installed, &elsewhere).unwrap();
        symlink(&elsewhere, &installed).unwrap();
        fs::remove_file(elsewhere.join("new.md")).unwrap();
        write_old_marker(&elsewhere);
        let report = install(&temp, &source_dir, false);
        assert_eq!(report.actions[0].status, SkillInstallStatus::Unchanged);
        assert!(!elsewhere.join("new.md").exists());
    }

    #[test]
    fn what_appears_in_a_copy_while_it_is_prepared_is_kept() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        for file in ["notes", "one", "two"] {
            fs::write(source_dir.join(file), "plugin").unwrap();
        }
        let mut plan = SkillPlan::new(&skill("demo-skill", source_dir)).unwrap();
        // One file on a target that ignores case.
        for (name, twin) in [("one", "Twin"), ("two", "twin")] {
            let mut copies = plan.copies.iter_mut();
            let copy = copies.find(|copy| copy.path_in_skill == Path::new(name));
            copy.unwrap().path_in_skill = twin.into();
        }
        let installed = write_skill(&temp.path().join("skills"), "demo-skill");
        fs::write(installed.join("notes"), "own").unwrap();

        let additions = ["notes", "Twin", "twin"].map(Path::new);
        let added = extend_skill_dir(&plan, &installed, &marker(), &additions);

        let content = fs::read_to_string(installed.join("notes")).unwrap();
        assert_eq!(content, "own");
        added.unwrap();
        assert!(installed.join("twin").is_file());
    }

    #[test]
    fn a_file_created_after_the_last_check_is_kept() {
        let temp = TempDir::new().unwrap();
        let path = |name| temp.path().join(name);
        fs::write(path("staged"), "plugin").unwrap();
        fs::write(path("own"), "own").unwrap();

        for (name, expected) in [("own", "own"), ("vacant", "plugin")] {
            add_if_vacant(&path("staged"), &path(name)).unwrap();
            assert_eq!(fs::read_to_string(path(name)).unwrap(), expected);
        }
    }

    #[test]
    fn a_skill_that_fails_does_not_hold_up_the_others() {
        let temp = TempDir::new().unwrap();
        let skills = ["broken", "demo-skill"]
            .map(|name| skill(name, write_skill(&temp.path().join("source"), name)));
        let skills_root = temp.path().join("home/.agents/skills");
        fs::create_dir_all(skills_root.join("broken")).unwrap();
        fs::write(skills_root.join("broken").join(MARKER_FILE), "{").unwrap();

        let error = install_skills(&skills, &options(&temp, false)).unwrap_err();

        assert!(error.to_string().contains("parse skill marker"), "{error}");
        assert!(skills_root.join("demo-skill/SKILL.md").is_file());
    }

    /// The limit counts for a whole process, so the test runs again in its own.
    #[cfg(unix)]
    #[test]
    fn a_long_chain_of_links_does_not_use_up_the_open_files() {
        use std::os::unix::fs::symlink;
        const FOLDER: &str = "folder-with-file-limit=";
        let folder = std::env::args().find_map(|arg| Some(arg.strip_prefix(FOLDER)?.to_string()));
        let Some(folder) = folder else {
            // Deleted here, where the limit doesn't count.
            let temp = TempDir::new().unwrap();
            let output = std::process::Command::new("sh")
                .args(["-c", "ulimit -n 100 && exec \"$0\" \"$@\""])
                .arg(std::env::current_exe().unwrap())
                .args(["--exact", "--nocapture", "--test-threads=1"])
                .arg("tests::a_long_chain_of_links_does_not_use_up_the_open_files")
                .arg(format!("{FOLDER}{}", temp.path().display()))
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let passed = output.status.success() && stdout.contains("ok. 1 passed");
            assert!(passed, "{stdout}\n{stderr}");
            return;
        };
        let temp = TempDir::new_in(folder).unwrap();
        let plugin = temp.path().join("plugin");
        let source_dir = write_skill(&plugin, "demo-skill");
        for level in 0..150 {
            let folder = plugin.join(level.to_string());
            fs::create_dir(&folder).unwrap();
            symlink(format!("../{}", level + 1), folder.join("next")).unwrap();
        }
        fs::create_dir(plugin.join("150")).unwrap();
        symlink("../0", source_dir.join("next")).unwrap();
        fs::create_dir_all(plugin.join("deep").join("d/".repeat(150))).unwrap();
        symlink("../deep", source_dir.join("deep")).unwrap();
        let mut package = SkillPackage {
            provider_root: plugin.clone(),
            ..skill("demo-skill", source_dir)
        };

        // Reading the links must do with the few files that are left.
        let in_use: Vec<_> = (0..60).map(|_| fs::File::open(&plugin).unwrap()).collect();
        let report = install_package(&temp, package.clone(), false);
        assert_eq!(report.skipped, []);
        assert_eq!(report.actions[0].status, SkillInstallStatus::Installed);
        drop(in_use);

        // An update deletes the copy, which takes one for each folder in it.
        package.provider_version = "v2.0.0".to_string();
        let report = install_package(&temp, package, false);
        assert_eq!(report.actions[0].status, SkillInstallStatus::Updated);
        assert_incomplete(&report, "more than 64 folders, and 1 more link");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_above_the_skill_counts_toward_the_limits() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let plugin = temp.path().join("plugin");
        let shared = write_skill(&plugin.join("shared"), "demo-skill");
        // With SKILL.md, as many entries as links may lead to, plus the folder.
        for file in 1..MAX_LINKED_ENTRIES {
            fs::write(shared.join(file.to_string()), "").unwrap();
        }
        symlink("shared", plugin.join("skills")).unwrap();
        symlink("shared/demo-skill", plugin.join("linked")).unwrap();
        let install = |path: &str| {
            let package = SkillPackage {
                provider_root: plugin.clone(),
                ..skill("demo-skill", plugin.join(path))
            };
            install_package(&temp, package, true)
        };

        for path in ["skills/demo-skill", "linked"] {
            assert_skipped(&install(path), "10000 files and folders");
        }
        assert_eq!(install("shared/demo-skill").skipped, []);
        fs::remove_file(shared.join("1")).unwrap();
        for path in ["skills/demo-skill", "linked"] {
            assert_eq!(install(path).skipped, [], "{path}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_changes_after_its_check_is_not_followed_again() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        fs::create_dir(source_dir.join("docs")).unwrap();
        fs::write(source_dir.join("docs/notes"), "checked").unwrap();
        symlink("docs", source_dir.join("folder")).unwrap();
        symlink("docs/notes", source_dir.join("file")).unwrap();
        let plan = SkillPlan::new(&skill("demo-skill", source_dir.clone())).unwrap();

        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("notes"), "outside").unwrap();
        for (link, target) in [("folder", outside.clone()), ("file", outside.join("notes"))] {
            fs::remove_file(source_dir.join(link)).unwrap();
            symlink(target, source_dir.join(link)).unwrap();
        }
        let copy = temp.path().join("copy");
        plan.copy_to(&copy).unwrap();

        for file in ["folder/notes", "file"] {
            let content = fs::read_to_string(copy.join(file)).unwrap();
            assert_eq!(content, "checked", "{file}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_source_swapped_for_a_link_after_its_check_stops_the_install() {
        let temp = TempDir::new().unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("notes"), "outside").unwrap();
        let skills_root = temp.path().join("skills");
        let installed = write_skill(&skills_root, "demo-skill");
        fs::write(installed.join("SKILL.md"), "edited").unwrap();

        for (swapped, target) in [
            ("docs", outside.clone()),
            ("docs/notes", outside.join("notes")),
        ] {
            let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
            fs::create_dir(source_dir.join("docs")).unwrap();
            fs::write(source_dir.join("docs/notes"), "checked").unwrap();
            let plan = SkillPlan::new(&skill("demo-skill", source_dir.clone())).unwrap();
            let swapped = source_dir.join(swapped);
            fs::rename(&swapped, temp.path().join("moved")).unwrap();
            std::os::unix::fs::symlink(target, &swapped).unwrap();

            let error = replace_skill_dir(&plan, &installed, &marker()).unwrap_err();

            assert!(error.to_string().contains("docs/notes changed"), "{error}");
            // The copy from before is untouched, and nothing is left beside it.
            let content = fs::read_to_string(installed.join("SKILL.md")).unwrap();
            assert_eq!(content, "edited");
            assert_eq!(fs::read_dir(&skills_root).unwrap().count(), 1);
            fs::remove_dir_all(source_dir).unwrap();
            fs::remove_dir_all(temp.path().join("moved")).ok();
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_that_had_its_links_keeps_its_users_edits_when_one_breaks() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        fs::write(source_dir.join("data"), "").unwrap();
        std::os::unix::fs::symlink("data", source_dir.join("notes")).unwrap();
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        install(&temp, &source_dir, false);
        fs::write(installed.join("SKILL.md"), "edited").unwrap();

        // Broken, then back again.
        for (from, to) in [("data", "moved"), ("moved", "data")] {
            fs::rename(source_dir.join(from), source_dir.join(to)).unwrap();
            let report = install(&temp, &source_dir, false);
            assert_eq!(report.actions[0].status, SkillInstallStatus::Unchanged);
        }
        let content = fs::read_to_string(installed.join("SKILL.md")).unwrap();
        assert_eq!(content, "edited");
    }

    #[cfg(unix)]
    #[test]
    fn a_link_that_was_left_out_is_added_once_it_can_be_copied() {
        use std::os::unix::fs::symlink;
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        symlink("SKILL.md", source_dir.join("good")).unwrap();
        for link in ["repaired", "replaced", "broken"] {
            symlink("missing", source_dir.join(link)).unwrap();
        }
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        install(&temp, &source_dir, false);

        for file in ["repaired", "replaced"] {
            fs::remove_file(source_dir.join(file)).unwrap();
            match file {
                "repaired" => symlink("SKILL.md", source_dir.join(file)).unwrap(),
                _ => fs::write(source_dir.join(file), "").unwrap(),
            }
            let report = install(&temp, &source_dir, false);
            assert_eq!(report.actions[0].status, SkillInstallStatus::Updated);
            assert!(installed.join(file).is_file(), "{file}");
            assert_incomplete(&report, "broken does not resolve");
            // One link is still broken, which is no reason to do it again.
            let report = install(&temp, &source_dir, false);
            assert_eq!(report.actions[0].status, SkillInstallStatus::Unchanged);
        }
    }

    /// Older hosts copied what a linked `skills` folder holds.
    #[cfg(unix)]
    #[test]
    fn a_complete_old_copy_from_a_linked_skills_folder_is_left_alone() {
        let temp = TempDir::new().unwrap();
        let plugin = temp.path().join("plugin");
        write_skill(&plugin.join("shared"), "demo-skill");
        std::os::unix::fs::symlink("shared", plugin.join("skills")).unwrap();
        let package = SkillPackage {
            provider_root: plugin.clone(),
            ..skill("demo-skill", plugin.join("skills/demo-skill"))
        };
        install_package(&temp, package.clone(), false);
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        write_old_marker(&installed);
        fs::write(installed.join("SKILL.md"), "edited").unwrap();

        // Only the marker is new the first time.
        for status in [SkillInstallStatus::Updated, SkillInstallStatus::Unchanged] {
            let report = install_package(&temp, package.clone(), false);
            assert_eq!(report.actions[0].status, status);
            let content = fs::read_to_string(installed.join("SKILL.md")).unwrap();
            assert_eq!(content, "edited");
        }
    }

    /// Where a target ignores case, a `skill.md` that is copied after
    /// `SKILL.md` would replace it, and a linked `Notes` the plugin's `notes`.
    #[test]
    fn linked_files_are_copied_first_and_the_skill_file_last() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        for file in 0..20 {
            fs::write(source_dir.join(file.to_string()), "").unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink("0", source_dir.join(format!("link-{file}"))).unwrap();
        }

        let plan = SkillPlan::new(&skill("demo-skill", source_dir)).unwrap();

        let last = plan.copies.last().unwrap();
        assert_eq!(last.path_in_skill, Path::new("SKILL.md"));
        let files = plan.copies.iter().filter(|copy| !copy.is_dir);
        assert!(files.is_sorted_by_key(|copy| !copy.linked));
    }

    /// macOS and Windows find this file as `SKILL.md`.
    #[test]
    fn a_skill_file_in_lowercase_is_installed() {
        let temp = TempDir::new().unwrap();
        let source_dir = temp.path().join("source");
        fs::create_dir(&source_dir).unwrap();
        fs::write(source_dir.join("skill.md"), "demo").unwrap();

        let report = install(&temp, &source_dir, false);

        assert_eq!(report.skipped, []);
        let installed = temp.path().join("home/.agents/skills/demo-skill/skill.md");
        assert_eq!(fs::read_to_string(installed).unwrap(), "demo");
    }

    #[test]
    fn an_old_copy_of_a_skill_without_links_is_left_alone() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        install(&temp, &source_dir, false);
        fs::write(installed.join("SKILL.md"), "edited").unwrap();
        write_old_marker(&installed);

        let report = install(&temp, &source_dir, false);

        assert_eq!(report.actions[0].status, SkillInstallStatus::Unchanged);
        let content = fs::read_to_string(installed.join("SKILL.md")).unwrap();
        assert_eq!(content, "edited");
    }

    #[cfg(unix)]
    #[test]
    fn special_files_are_never_opened() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        // Opening a pipe nobody writes to would block.
        let make_pipe = |path: PathBuf| {
            let made = std::process::Command::new("mkfifo").arg(path).status();
            assert!(made.unwrap().success());
        };
        make_pipe(source_dir.join("pipe"));
        std::os::unix::fs::symlink("pipe", source_dir.join("linked-pipe")).unwrap();

        let report = install(&temp, &source_dir, false);
        assert_incomplete(&report, "linked-pipe leads to neither");
        assert_eq!(report.actions[0].status, SkillInstallStatus::Installed);
        let installed = temp.path().join("home/.agents/skills/demo-skill");
        assert!(installed.join("SKILL.md").is_file());
        assert!(!installed.join("pipe").exists());
        assert!(!installed.join("linked-pipe").exists());

        fs::remove_file(source_dir.join("SKILL.md")).unwrap();
        make_pipe(source_dir.join("SKILL.md"));
        assert_skipped(
            &install(&temp, &source_dir, false),
            "SKILL.md is not a file",
        );
    }

    #[test]
    fn validates_agent_skill_names() {
        assert!(is_valid_skill_name("demo-skill-1"));
        assert!(!is_valid_skill_name("Demo"));
        assert!(!is_valid_skill_name("-demo"));
        assert!(!is_valid_skill_name("demo--skill"));
    }

    #[test]
    fn installs_skills_to_requested_agent_target() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");

        let options = SkillInstallOptions {
            home_dir: temp.path().join("home"),
            agents: vec![SkillAgent::Pi],
            detected_only: false,
            dry_run: false,
            force: false,
        };
        let report = install_skills(&[skill("demo-skill", source_dir)], &options).unwrap();

        assert_eq!(report.available_skills, 1);
        assert_eq!(report.actions[0].status, SkillInstallStatus::Installed);
        assert!(
            options
                .home_dir
                .join(".pi/agent/skills/demo-skill/SKILL.md")
                .exists()
        );
    }

    #[test]
    fn defaults_to_global_open_skill_target_once() {
        let temp = TempDir::new().unwrap();
        let home_dir = temp.path().join("home");
        fs::create_dir_all(home_dir.join(".agents/skills")).unwrap();
        fs::create_dir_all(home_dir.join(".codex")).unwrap();

        let options = SkillInstallOptions {
            home_dir: home_dir.clone(),
            agents: Vec::new(),
            detected_only: true,
            dry_run: true,
            force: false,
        };
        let targets = resolve_targets(&options);

        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].agent, SkillAgent::Global);
        assert_eq!(targets[0].root, home_dir.join(".agents/skills"));
    }

    #[test]
    fn launch_time_agent_options_do_not_create_missing_skill_roots() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");
        let mut options = SkillInstallOptions::for_agent(SkillAgent::Goose).unwrap();
        options.home_dir = temp.path().join("home");

        let report = install_skills(&[skill("demo-skill", source_dir)], &options).unwrap();

        assert!(report.targets.is_empty());
        assert!(report.actions.is_empty());
        assert!(!options.home_dir.join(".agents").exists());
    }

    #[test]
    fn skips_user_owned_conflicts_without_force() {
        let temp = TempDir::new().unwrap();
        let source_dir = write_skill(&temp.path().join("source"), "demo-skill");

        let home_dir = temp.path().join("home");
        let existing = home_dir.join(".agents/skills/demo-skill");
        fs::create_dir_all(&existing).unwrap();
        fs::write(existing.join("SKILL.md"), "---\ndescription: mine\n---\n").unwrap();

        let options = SkillInstallOptions {
            home_dir,
            agents: vec![SkillAgent::Codex],
            detected_only: false,
            dry_run: false,
            force: false,
        };
        let report = install_skills(&[skill("demo-skill", source_dir)], &options).unwrap();

        assert_eq!(
            report.actions[0].status,
            SkillInstallStatus::SkippedConflict
        );
    }
}
