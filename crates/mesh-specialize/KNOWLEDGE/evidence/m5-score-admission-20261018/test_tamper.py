# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B test_tamper.py [PACKAGE_DIRECTORY]
from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable

sys.dont_write_bytecode = True
from admission import EvidenceError, check_lifecycle, check_scores, load, require
from verify import check_bindings, check_files


def mutate_json(path: Path, mutation: Callable) -> None:
    value = load(path)
    mutation(value)
    path.write_text(json.dumps(value) + "\n")


def set_field(path: Path, keys: tuple[str | int, ...], value) -> None:
    def mutation(document) -> None:
        selected = document
        for key in keys[:-1]:
            selected = selected[key]
        selected[keys[-1]] = value
    mutate_json(path, mutation)


def raw_word(path: Path, word: bytes) -> None:
    data = path.read_bytes()
    path.write_bytes(word + data[len(word):])


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).resolve().parent
    manifest = "originals/candidate/manifest.json"
    raw = "originals/candidate/wikitext-00.scores.bin"
    cases = [
        ("target", lambda root: raw_word(root / raw, struct.pack("<I", 248319)), check_scores, "raw target"),
        ("extent", lambda root: (root / raw).write_bytes((root / raw).read_bytes()[:-1]), check_scores, "raw extent"),
        ("NaN", lambda root: raw_word(root / raw, (root / raw).read_bytes()[:4] + struct.pack("<f", float("nan"))), check_scores, "raw finiteness"),
        ("sum", lambda root: set_field(root / manifest, ("overall", "total_nll"), 0), check_scores, "raw aggregate sum"),
        ("score_mode", lambda root: set_field(root / manifest, ("score_mode",), "decode"), check_scores, "score mode"),
        ("counter", lambda root: set_field(root / manifest, ("stream_forward", "verify_schedule", "selected_fp8_w16s1"), 1631), check_scores, "selected_fp8_w16s1"),
        ("quality", lambda root: set_field(root / manifest, ("model_quality_passed",), True), check_scores, "quality flags"),
        ("exit", lambda root: set_field(root / "originals/candidate.command.exit.json", ("exit",), 1), check_scores, "raw/check exits"),
        ("ENV", lambda root: set_field(root / manifest, ("environment", "MESH_SPECIALIZE_SCORE_MODE"), "decode"), check_scores, "actual environment"),
        ("profile", lambda root: set_field(root / manifest, ("profiles", "fp8"), "exact-a8-v1"), check_scores, "profiles"),
        ("logit_hash_syntax", lambda root: set_field(root / manifest, ("streams", 0, "full_logits_sha256"), "bad"), check_scores, "recorded hash syntax only"),
        ("added", lambda root: (root / "extra").write_bytes(b"x"), check_files, "exact membership"),
        ("missing", lambda root: (root / raw).unlink(), check_files, "exact membership"),
        ("binding", lambda root: set_field(root / "bindings.json", (0, "sha256"), "0" * 64), check_bindings, "original binding hash/bytes"),
        ("path", lambda root: set_field(root / "package.json", ("files", 0, "path"), "../escape"), check_files, "unsafe package path"),
        ("permission_mode", lambda root: (root / raw).chmod(0o644), check_files, "file permission mode"),
        ("symlink", lambda root: (root / "extra").symlink_to("README.md"), check_files, "symlink"),
        ("health", lambda root: set_field(root / "originals/health.before.json", ("http_code",), "500"), check_lifecycle, "health 200"),
        ("unit", lambda root: set_field(root / "originals/final-audit.json", ("unit",), "ActiveState=active\nSubState=running\n"), check_lifecycle, "unit inactive"),
        ("owned", lambda root: set_field(root / "originals/final-audit.json", ("owned_processes_absent",), False), check_lifecycle, "post-restoration leader-PID absence receipt"),
        ("review", lambda root: set_field(root / "package.json", ("review_status",), "APPROVED"), check_files, "review metadata"),
        ("lifecycle_upgrade", lambda root: set_field(root / "package.json", ("lifecycle_order_verified",), True), check_files, "cleanup ordering unverified"),
        ("admission_erased", lambda root: set_field(root / "package.json", ("admission_verified",), False), check_files, "admission verification metadata"),
        ("cross_engine_upgrade", lambda root: set_field(root / "package.json", ("cross_engine_qualified",), True), check_files, "cross-engine unqualified"),
        ("campaign_upgrade", lambda root: set_field(root / "package.json", ("campaign_status",), "APPROVED"), check_files, "campaign blocked"),
        ("independent_review_upgrade", lambda root: set_field(root / "review.json", ("status",), "APPROVED"), check_files, "independent review blocked"),
        ("review_lifecycle_upgrade", lambda root: set_field(root / "review.json", ("lifecycle_order_verified",), True), check_files, "independent review blocked"),
        ("blocker_erased", lambda root: set_field(root / "review.json", ("blocker",), ""), check_files, "independent review blocked"),
    ]
    results = []
    for name, mutation, checker, expected in cases:
        with tempfile.TemporaryDirectory(prefix="m5-tamper-") as temporary:
            root = Path(temporary) / "package"
            shutil.copytree(source, root)
            for path in [root, *root.rglob("*")]:
                path.chmod(0o755 if path.is_dir() else 0o644)
            mutation(root)
            for path in [root, *root.rglob("*")]:
                if not path.is_symlink():
                    mode = 0o555 if path.is_dir() else 0o444
                    path.chmod(0o644 if name == "permission_mode" and path == root / raw else mode)
            try:
                try:
                    if checker is check_scores:
                        checker(root, "candidate")
                    else:
                        checker(root)
                except EvidenceError as error:
                    require(str(error) == expected, f"{name}: expected {expected!r}, got {str(error)!r}")
                else:
                    raise EvidenceError(f"{name}: semantic checker accepted tamper")
                process = subprocess.run([sys.executable, "-B", str(source / "verify.py"), str(root)],
                                         capture_output=True, text=True, check=False)
                require(process.returncode != 0, f"{name}: CLI accepted tamper")
                results.append(dict(case=name, semantic_rejection=expected, verifier_exit=process.returncode))
            finally:
                for path in [root, *root.rglob("*")]:
                    if not path.is_symlink():
                        path.chmod(0o755 if path.is_dir() else 0o644)
    print(json.dumps(dict(exit=0, negative_tests=results, owned_temporary_copies_cleaned=True), indent=2))


if __name__ == "__main__":
    main()
