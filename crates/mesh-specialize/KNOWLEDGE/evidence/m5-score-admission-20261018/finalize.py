# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
# How to run: python3 -B finalize.py (one-time, owned local package only).
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def save(name: str, value) -> None:
    (ROOT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def package() -> None:
    entries = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name != "package.json":
            data = path.read_bytes()
            entries.append(dict(path=str(path.relative_to(ROOT)), bytes=len(data),
                                sha256=hashlib.sha256(data).hexdigest()))
    save("package.json", dict(schema=1, scope="ADMISSION_ONLY", review_status="PENDING", files=entries))


def seal() -> None:
    for path in ROOT.rglob("*"):
        path.chmod(0o555 if path.is_dir() else 0o444)
    ROOT.chmod(0o555)


def run(name: str):
    result = subprocess.run([sys.executable, "-B", str(ROOT / name)], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(result.returncode)
    return dict(argv=[sys.executable, "-B", str(ROOT / name)], exit=result.returncode, stdout=result.stdout, stderr=result.stderr)


def main() -> None:
    compiled = []
    for path in sorted(ROOT.rglob("*.py")):
        source = path.read_text()
        compile(source, str(path), "exec")
        compiled.append(str(path.relative_to(ROOT)))
        if path.name == "collect.py":
            tree = ast.parse(source)
            assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "REMOTE_CODE" for target in node.targets))
            snippet = ast.literal_eval(assignment.value)
            compile(snippet, "collect.py:REMOTE_CODE", "exec")
            compiled.append("collect.py:REMOTE_CODE")
    for path in ROOT.glob("*.py"):
        lines = [line for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
        if len(lines) > 250:
            raise SystemExit(f"authored Python exceeds 250 pure lines: {path.name}: {len(lines)}")
    package()
    seal()
    verified = run("verify.py")
    tested = run("test_tamper.py")
    ROOT.chmod(0o755)
    save("verification.json", dict(compilation=dict(exit=0, files=compiled), verifier=verified, tamper=tested,
        review_status="PENDING", original_collectors_executed=False, gpu_or_services_used=False,
        python=sys.version, initial_validation_attempt=dict(exit=1, interpreter="/usr/bin/python3 3.9.6",
            reason="Compile-only parse of preserved original checker rejected match syntax; no original execution")))
    (ROOT / "package.json").chmod(0o644)
    package()
    seal()
    final_verified = run("verify.py")
    final_tested = run("test_tamper.py")
    if final_verified != verified or final_tested != tested:
        raise SystemExit("final verification differs from recorded verification")
    paths = [path for path in ROOT.rglob("*") if path.is_file()]
    print(json.dumps(dict(path=str(ROOT), files=len(paths), bytes=sum(path.stat().st_size for path in paths),
        package_sha256=hashlib.sha256((ROOT / "package.json").read_bytes()).hexdigest(),
        original_receipts_sha256=hashlib.sha256((ROOT / "originals/receipts.sha256").read_bytes()).hexdigest(),
        verifier_exit=0, tamper_exit=0, negative_tests=len(json.loads(tested["stdout"])["negative_tests"])), indent=2))


if __name__ == "__main__":
    main()
