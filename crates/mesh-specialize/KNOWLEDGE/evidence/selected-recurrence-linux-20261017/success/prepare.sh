#!/usr/bin/env bash
set -euo pipefail
root=/home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-retry-20261017.YaBdDp
exec > "$root/prepare.log" 2>&1
set -x
tar xzf "$root/source.tar.gz" -C "$root/src"
cp "$root/"{main.rs,admission.rs,comparison.rs,Cargo.lock} "$root/runner/"
diff -u "$root/Cargo.toml" "$root/runner/Cargo.toml" > "$root/driver-path.diff" || test $? = 1
sha256sum "$root/runner/"{main.rs,admission.rs,comparison.rs,Cargo.toml,Cargo.lock} > "$root/driver-before.sha256"
tar xzf "$root/locked-cache.tar.gz" -C "$root/cargo-home/registry"
cd "$root/src"
sha256sum -c /home/ndizazzo/dev/mesh/worktrees/selected-reference-linux-20261017.PWBYYi/exported-source-before.sha256 > "$root/committed-source-binding.txt"
rg --files --hidden -0 | sort -z | xargs -0 sha256sum > "$root/source-before.sha256"
cd "$root"
sha256sum source.tar.gz locked-cache.tar.gz > transfers.sha256
python3 "$root/inspect-dependencies.py"
