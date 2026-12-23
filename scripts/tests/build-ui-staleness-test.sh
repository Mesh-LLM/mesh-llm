#!/usr/bin/env bash
# Endpoint settings and dotenv files must invalidate a cached UI build.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/ui/src" "$work/bin"
echo '{}' >"$work/ui/package.json"
echo 'lock' >"$work/ui/pnpm-lock.yaml"
echo 'packages: [.]' >"$work/ui/pnpm-workspace.yaml"
echo 'source' >"$work/ui/src/main.ts"
cat >"$work/bin/pnpm" <<'EOF'
#!/bin/sh
case "$1 $2" in
    'install --frozen-lockfile') mkdir -p node_modules; touch node_modules; echo install >>"$UI_TEST_INSTALL_LOG" ;;
    'run build') mkdir -p dist; echo page >dist/index.html; echo build >>"$UI_TEST_LOG" ;;
    *) exit 1 ;;
esac
EOF
chmod +x "$work/bin/pnpm"
export PATH="$work/bin:$PATH" UI_TEST_LOG="$work/builds"
export UI_TEST_INSTALL_LOG="$work/installs"
VITE_API_URL=https://one.example "$root/mesh/scripts/build-ui.sh" "$work/ui" >/dev/null
VITE_API_URL=https://one.example "$root/mesh/scripts/build-ui.sh" "$work/ui" >/dev/null
[[ "$(wc -l <"$UI_TEST_LOG" | tr -d ' ')" == 1 ]] || exit 1
VITE_API_URL=https://two.example "$root/mesh/scripts/build-ui.sh" "$work/ui" >/dev/null
[[ "$(wc -l <"$UI_TEST_LOG" | tr -d ' ')" == 2 ]] || exit 1
echo 'VITE_MANAGEMENT_API_URL=https://management.example' >"$work/ui/.env.production"
touch -t 203001010000 "$work/ui/.env.production"
VITE_API_URL=https://two.example "$root/mesh/scripts/build-ui.sh" "$work/ui" >/dev/null
[[ "$(wc -l <"$UI_TEST_LOG" | tr -d ' ')" == 3 ]] || exit 1
# Isolate each dependency input from the already-tested dotenv modification.
touch -t 200001010000 "$work/ui/.env.production"
for input in pnpm-workspace.yaml pnpm-lock.yaml package.json; do
    before_builds="$(wc -l <"$UI_TEST_LOG" | tr -d ' ')"
    before_installs="$(wc -l <"$UI_TEST_INSTALL_LOG" | tr -d ' ')"
    touch -t 203001010000 "$work/ui/$input"
    VITE_API_URL=https://two.example "$root/mesh/scripts/build-ui.sh" "$work/ui" >/dev/null
    [[ "$(wc -l <"$UI_TEST_LOG" | tr -d ' ')" == $((before_builds + 1)) ]] || exit 1
    [[ "$(wc -l <"$UI_TEST_INSTALL_LOG" | tr -d ' ')" == $((before_installs + 1)) ]] || exit 1
    touch -t 200001010000 "$work/ui/$input"
    VITE_API_URL=https://two.example "$root/mesh/scripts/build-ui.sh" "$work/ui" >/dev/null
    [[ "$(wc -l <"$UI_TEST_LOG" | tr -d ' ')" == $((before_builds + 1)) ]] || exit 1
    [[ "$(wc -l <"$UI_TEST_INSTALL_LOG" | tr -d ' ')" == $((before_installs + 1)) ]] || exit 1
done
echo 'UI build staleness: ok'
