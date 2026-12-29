#!/usr/bin/env bash
# install.sh forwards --skip-plugin-install only to a mesh-llm that knows it.
# The script is served from the site, so it can be newer than the release it
# installs.
set -euo pipefail

install="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/install.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/home" "$work/bin"

failures=0
expect() { # expect <help-output> <help-exit-status> <want-command-suffix> <installer args...>
    local help="$1" status="$2" want="$3" got
    shift 3
    printf '#!/bin/sh\necho "%s"\nexit %s\n' "$help" "$status" > "$work/bin/mesh-llm"
    chmod +x "$work/bin/mesh-llm"
    # The child shell, not this one, expands its positional arguments.
    # shellcheck disable=SC2016
    got="$(env -i PATH="$PATH" HOME="$work/home" MESH_LLM_INSTALL_DIR="$work/bin" \
        bash -c 'source "$1" && shift && parse_args "$@" && run_or_print_setup' \
        flag-test "$install" --no-setup "$@")" || got=FAIL
    if [[ "$got" != "Run this next: $work/bin/mesh-llm $want" ]]; then
        echo "FAIL: help '$help' (exit $status), args '$*': got '$got', want '... $want'" >&2
        failures=$((failures + 1))
    fi
}

expect "--skip-plugin-install" 0 "setup --skip-plugin-install" --skip-plugin-install
expect "--skip-runtime" 0 "setup" --skip-plugin-install
expect "--skip-runtime" 0 "setup --service" --skip-plugin-install --service
expect "" 1 "setup --skip-plugin-install" --skip-plugin-install
expect "--skip-runtime" 0 "setup"

((failures == 0)) || exit 1
echo "install-setup-flag-test: ok"
