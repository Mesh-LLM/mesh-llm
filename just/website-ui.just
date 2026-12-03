# Run the UI dev server with Vite HMR, proxying /api to mesh-llm (default: http://127.0.0.1:3131)
ui-dev api="http://127.0.0.1:3131" port="5173":
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{ ui_dir }}"
    MESH_UI_API_ORIGIN="{{ api }}" pnpm run dev -- --host 0.0.0.0 --port {{ port }}

# Run the UI dev server proxying to the public meshllm.cloud API
ui-dev-public: (ui-dev "https://public.meshllm.cloud")

# Install documentation-site dependencies.
docs-install:
    npm ci --prefix "{{ docs_dir }}"

# Run the site dev server (Nextra) on the default Next.js port. Serves the
# static marketing homepage from public/ and the documentation with hot
# reload.
docs-dev:
    npm --prefix "{{ docs_dir }}" run dev

# Build the documentation site (Nextra static export under out/) with the
# static marketing pages, search, and legacy /docs/pages/* redirects.
docs-build:
    npm --prefix "{{ docs_dir }}" run build

# Build the complete public website: the Nextra static export (marketing
# homepage, catalog, plugins directory, CLI explorer, crate landing, docs)
# plus the published Rust crate API reference, all under
# mesh/docs-site/out.
website-build:
    npm --prefix "{{ docs_dir }}" run build
    just crate-docs

# Regenerate and verify the deterministic CLI inventory without running the
# full site build. The generated bootstrap is intentionally ignored and
# cleaned with the rest of the site artifacts.
cli-inventory-check:
    cd "{{ docs_dir }}" && npm run check:cli

# Build Rustdoc for the crates published by the release workflow and merge
# it into the documentation-site static export under out/crates/.
crate-docs:
    scripts/build-crate-docs.sh

# Run the public website dev server (same as docs-dev).
website-dev: docs-dev

# Remove generated website output and build state.
website-clean:
    npm --prefix "{{ docs_dir }}" run clean

# Run UI unit tests (vitest)
ui-test:
    cd "{{ ui_dir }}" && pnpm test
