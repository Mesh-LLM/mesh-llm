//! Exact command coverage, literal paths, environments, and executable identity.
use super::{DynResult, HARNESS_ENV, Job, Manifest, PLAN_SCHEMA, Plan, Side, require};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{self, Read},
    path::{Component, Path},
};

pub(super) fn admit(manifest: &Manifest, plan: &Plan, root: &Path) -> DynResult<()> {
    require(plan.schema == PLAN_SCHEMA, "wrong command plan schema")?;
    let expected: BTreeSet<_> = manifest
        .cells
        .iter()
        .flat_map(|cell| {
            (0..manifest.pairs).flat_map(move |pair| {
                [Side::Ours, Side::Ninfer].map(move |side| (cell.key.clone(), pair, side))
            })
        })
        .collect();
    let actual: BTreeSet<_> = plan
        .jobs
        .iter()
        .map(|j| (j.cell.clone(), j.pair, j.side))
        .collect();
    require(
        actual == expected && actual.len() == plan.jobs.len(),
        "command plan coverage mismatch",
    )?;
    let mut directories = Vec::new();
    let mut executables = BTreeSet::new();
    for (index, job) in plan.jobs.iter().enumerate() {
        let observed = u8::try_from(index % 2)?;
        let first = if job.pair.is_multiple_of(2) {
            Side::Ours
        } else {
            Side::Ninfer
        };
        require(
            job.pair_position == observed && observed == u8::from(job.side != first),
            "command order/position must alternate serial pairs",
        )?;
        if observed == 1 {
            let previous = &plan.jobs[index - 1];
            require(
                job.cell == previous.cell && job.pair == previous.pair,
                "paired processes must be adjacent",
            )?;
        }
        require(
            clean_absolute(&job.executable),
            "executable must be an absolute literal path",
        )?;
        require(
            clean_absolute(&job.receipt_directory)
                && job.receipt_directory.starts_with(root)
                && job.receipt_directory != root,
            "receipt directory must be a literal child of output root",
        )?;
        let relative = job.receipt_directory.strip_prefix(root)?;
        require(
            relative.components().next().is_some_and(|c| {
                ![
                    "collector",
                    "attempts",
                    "manifest.json",
                    "commands.json",
                    "quality.json",
                    "samples.json",
                    "parity.json",
                    "runner-status.json",
                ]
                .iter()
                .any(|name| c.as_os_str() == *name)
            }),
            "reserved receipt directory",
        )?;
        require(
            !job.receipt_directory.try_exists()?
                && fs::symlink_metadata(&job.receipt_directory).is_err(),
            "receipt directory already exists",
        )?;
        for ancestor in job.receipt_directory.ancestors().skip(1) {
            if ancestor == root {
                break;
            }
            match fs::symlink_metadata(ancestor) {
                Ok(metadata) => require(
                    metadata.file_type().is_dir(),
                    "receipt ancestor is not a real directory",
                )?,
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        require(
            !directories.iter().any(|other: &&Path| {
                job.receipt_directory.starts_with(other)
                    || other.starts_with(&job.receipt_directory)
            }),
            "overlapping receipt directories",
        )?;
        directories.push(job.receipt_directory.as_path());
        require(
            job.args
                .iter()
                .any(|arg| Some(arg.as_str()) == job.receipt_directory.to_str()),
            "exact receipt directory must occur in argv",
        )?;
        let mut keys = BTreeSet::new();
        for (key, value) in &job.env {
            require(
                !key.is_empty()
                    && !key.contains(['=', '\0'])
                    && !value.contains('\0')
                    && keys.insert(key),
                "invalid/duplicate environment key",
            )?;
        }
        clock_lead_env(job, manifest)?;
        opt_in_env(job, manifest)?;
        if executables.insert((job.executable.clone(), job.side)) {
            verify_executable(job, manifest)?;
        }
    }
    Ok(())
}

/// Ours receives the manifest warm-up only through its explicit environment; NInfer
/// receives it from the manifest inside `parity-bench-ninfer`, never from the plan.
fn clock_lead_env(job: &Job, manifest: &Manifest) -> DynResult<()> {
    let values: Vec<_> = job
        .env
        .iter()
        .filter(|(key, _)| key == CLOCK_LEAD_ENV)
        .map(|(_, value)| value.as_str())
        .collect();
    let expected = match (job.side, manifest.expected_clock_lead_us()) {
        (Side::Ours, Some(duration)) => vec![duration.to_string()],
        _ => Vec::new(),
    };
    require(
        values
            .iter()
            .copied()
            .eq(expected.iter().map(String::as_str)),
        "job clock-lead environment differs from the manifest warm-up",
    )
}

const CLOCK_LEAD_ENV: &str = "MESH_SPECIALIZE_BENCH_CLOCK_LEAD_US";

/// Every ours job carries exactly the declared opt-ins and no other non-harness
/// `MESH_SPECIALIZE_*` key; NInfer jobs carry none of the declared keys.
fn opt_in_env(job: &Job, manifest: &Manifest) -> DynResult<()> {
    let declared: BTreeSet<_> = manifest
        .ours_opt_in_env
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    match job.side {
        Side::Ours => {
            let observed: BTreeSet<_> = job
                .env
                .iter()
                .filter(|(key, _)| {
                    key.starts_with("MESH_SPECIALIZE_") && !HARNESS_ENV.contains(&key.as_str())
                })
                .map(|(key, value)| (key.as_str(), value.as_str()))
                .collect();
            require(
                observed == declared,
                "ours job opt-in environment differs from the manifest",
            )
        }
        Side::Ninfer => require(
            !job.env
                .iter()
                .any(|(key, _)| declared.iter().any(|(declared, _)| declared == key)),
            "NInfer job carries an ours opt-in key",
        ),
    }
}

fn clean_absolute(path: &Path) -> bool {
    path.is_absolute()
        && path.components().all(|c| {
            matches!(
                c,
                Component::Prefix(_) | Component::RootDir | Component::Normal(_)
            )
        })
}

pub(super) fn verify_executable(job: &Job, manifest: &Manifest) -> DynResult<()> {
    let build = manifest.builds.get(&job.side).ok_or("missing side build")?;
    let mut file = File::open(&job.executable)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    require(
        hex::encode(hash.finalize()) == build.executable_sha256,
        "executable digest mismatch",
    )
}
