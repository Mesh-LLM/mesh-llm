#!/usr/bin/env bash
# Plugin authors build for targets which the host may not support.
set -euo pipefail

cd "$(dirname "$0")/../.."
deps="$(cargo tree --locked --target all -p mesh-llm-plugin -e normal,build --prefix none)"
if grep -E '^(mesh-llm-config |skippy-)' <<<"$deps" >&2; then
    echo 'the standalone plugin SDK pulls in host configuration or Skippy' >&2
    exit 1
fi
