# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
# Run: python3 provenance.py FRESH_ROOT
"""Bind the source snapshot, archived control, and frozen prompt fixtures."""

import hashlib
import json
import pathlib
import shutil
import sys
import tarfile

root = pathlib.Path(sys.argv[1])
control = root.parent / "item26-matrix-20261017.EoD2WZ"


def digest(path: pathlib.Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_hashes(path: pathlib.Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    with tarfile.open(path) as archive:
        for member in archive.getmembers():
            if member.isfile():
                with archive.extractfile(member) as stream:
                    hashes[member.name.removeprefix("./")] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
    return hashes


baseline = archive_hashes(control / "source.tar")
git_baseline = archive_hashes(root / "baseline-git.tar")
current = archive_hashes(root / "source.tar")
baseline_git_differences = sorted(
    name for name in baseline.keys() | git_baseline.keys()
    if baseline.get(name) != git_baseline.get(name)
)
rust_differences = sorted(
    name for name in baseline.keys() | current.keys()
    if name.endswith((".rs", ".ptx")) and baseline.get(name) != current.get(name)
)
expected_rust = sorted([
    "crates/mesh-specialize/src/kernels.rs",
    "crates/mesh-specialize/src/kernels/committed_output_timing.rs",
    "crates/mesh-specialize/src/kernels/cuda/resident_model_bench.rs",
    "crates/mesh-specialize/src/kernels/cuda/resident_model_bench/speculation.rs",
    "crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/accounting.rs",
    "crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/bench.rs",
    "crates/mesh-specialize/src/kernels/cuda/stream_forward/speculation/decode.rs",
])
device_differences = [name for name in baseline.keys() | current.keys()
                      if "/kernels/nvptx/" in name and baseline.get(name) != current.get(name)]
build_differences = [name for name in baseline.keys() | current.keys()
                     if (name.endswith(("Cargo.toml", "Cargo.lock")) or
                         name in ("justfile", "just/specialize.just", "just/build.just", ".cargo/config.toml") or
                         name.startswith("scripts/cargo-linker")) and
                     baseline.get(name) != current.get(name)]
frozen = control / "item26-b/frozen/matched-prompts.json"
prompts = json.loads(frozen.read_text())["prompts"]
fixture_rows = []
shutil.copy2(frozen, root / "fixtures/matched-prompts.json")
for prompt in prompts:
    tokens = prompt["tokens"]
    assert len(tokens) == prompt["token_count"]
    target = root / "fixtures" / (prompt["name"] + ".txt")
    target.write_text(",".join(map(str, tokens)) + "\n")
    fixture_rows.append({"name": prompt["name"], "input_tokens": len(tokens),
                         "csv_path": str(target), "csv_sha256": digest(target)})
eos_rows = []
for name in ("pending", "short"):
    original = control / "src/crates/mesh-specialize/KNOWLEDGE/evidence/stream-eos-20261006" / f"tokens-eos-{name}.txt"
    tokens = [int(token) for token in original.read_text().strip().split(",")]
    target = root / "fixtures" / original.name
    shutil.copy2(original, target)
    eos_rows.append({"name": name, "input_tokens": len(tokens),
                     "original": str(original), "csv_path": str(target), "sha256": digest(target)})
assert len(prompts) == 5
assert not baseline_git_differences
assert rust_differences == expected_rust
assert not device_differences and not build_differences
expected = {"source.tar": "5ee0c876865d306633ef6725a3161518a9728db6d76aa3bd9da3cffd9c09081d",
            "bundle/xtask": "e480510f5197c7349d32246f38246307850bbc11bfdc3d59abc41594864cdff1",
            "bundle/probes.ptx": "0dd8e1fd2c04372423587e20c79b2145a71c70dffe05791e5055f5f3534b828e"}
assert all(digest(control / name) == value for name, value in expected.items())
manifest = {
    "head": (root / "head.txt").read_text().strip(),
    "source_archive_sha256": digest(root / "source.tar"),
    "diff_sha256": digest(root / "worktree.diff"),
    "snapshot_paths": len((root / "paths.nul").read_bytes().split(b"\0")) - 1,
    "untracked_included": ["crates/mesh-specialize/src/kernels/committed_output_timing.rs"],
    "control_root": str(control), "control_hashes_verified": expected,
    "control_source_revision": "ebedf30c9be4f45641a02c71aa7606d1d584eef9",
    "control_revision_evidence": "item26-b/manifest.json source_archive plus complete archive byte comparison to local git archive",
    "baseline_archive_file_count": len(baseline),
    "baseline_archive_vs_git_differences": baseline_git_differences,
    "all_rust_ptx_differences": rust_differences,
    "device_source_differences": device_differences,
    "build_input_differences": build_differences,
    "committed_rust_diff_empty": (root / "committed-rust.diff").stat().st_size == 0,
    "source_hashes": {name: {"control": baseline.get(name), "instrumented": current.get(name)} for name in rust_differences},
    "prompts": fixture_rows, "eos_fixtures": eos_rows,
    "frozen_prompts_sha256": digest(frozen),
    "ptx_recipe_adapter": "tooling/rustup is a bounded dispatcher to installed nightly-2026-09-25 binaries; recipe unchanged; no toolchain installation",
    "gpu_workloads_run": False,
}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
