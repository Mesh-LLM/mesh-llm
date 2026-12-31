# Checks run by CI and before a pull request. Every recipe is a plain command;
# nothing here builds a helper tool first.

# Format, lint, and shell checks.
lint *ARGS:
    cargo fmt --all -- --check
    CARGO_BUILD_WARNINGS=deny cargo clippy --workspace --all-targets {{ ARGS }} -- -D warnings
    CARGO_BUILD_WARNINGS=deny cargo clippy -p mesh-llm-nodejs --no-default-features --features client-only --all-targets {{ ARGS }} -- -D warnings
    node mesh/sdk/node/scripts/check-client-deps.mjs
    node scripts/tests/node-client-deps-test.mjs
    scripts/tests/node-sdk-packages-test.sh
    bash mesh/scripts/check-sdk-contract.sh
    npm test --prefix mesh/sdk/node
    shellcheck scripts/*.sh scripts/tests/*.sh mesh/scripts/*.sh
    scripts/tests/skippy-pin-test.sh
    scripts/tests/skippy-source-test.sh
    scripts/tests/build-skippy-runtime-test.sh
    scripts/tests/fetch-skippy-runtime-test.sh
    scripts/tests/ci-resolve-skippy-test.sh
    scripts/tests/ci-skippy-ref-test.sh
    scripts/tests/ci-pin-skippy-test.sh
    scripts/tests/ci-skippy-runtime-test.sh
    python3 scripts/tests/ci-cpu-host-smoke-test.py
    scripts/tests/release-skippy-runtime-test.sh
    scripts/tests/release-version-test.sh
    python3 scripts/tests/release-provenance-predicate-test.py
    python3 scripts/tests/ci-two-node-split-smoke-test.py
    python3 scripts/tests/ci-host-loss-smoke-test.py
    python3 scripts/tests/ci-split-stage-loss-smoke-test.py
    scripts/tests/install-asset-test.sh
    scripts/tests/install-setup-flag-test.sh
    scripts/tests/install-validate-test.sh
    scripts/tests/install-hardening-test.sh
    scripts/tests/check-host-imports-test.sh
    scripts/tests/prepare-ort-build-dirs-test.sh
    scripts/tests/check-release-readiness-test.sh
    scripts/tests/packaging-handoff-test.sh
    scripts/tests/wait-packaging-receipt-test.sh
    scripts/tests/package-runtime-platform-test.sh
    if command -v powershell >/dev/null 2>&1; then \
        powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tests/windows-release-zip-test.ps1; \
    elif command -v pwsh >/dev/null 2>&1; then \
        pwsh -NoProfile -File scripts/tests/windows-release-zip-test.ps1; \
    fi
    if [ "{{ os() }}" = windows ]; then \
        powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tests/windows-install-rollback-test.ps1 && \
        powershell -NoProfile -ExecutionPolicy Bypass -File scripts/tests/build-skippy-windows-test.ps1; \
    fi
    scripts/tests/swift-toolchain-test.sh
    scripts/tests/native-sdk-package-test.sh
    scripts/tests/build-ui-staleness-test.sh
    scripts/tests/plugin-sdk-dependencies-test.sh
    scripts/tests/published-crates-test.sh
    scripts/tests/ci-website-test.sh
    scripts/tests/create-compatibility-aliases-test.sh
    python3 scripts/tests/sim-cluster-test.py
    python3 scripts/tests/just-model-cache-test.py

# Dependencies against the RustSec advisory database; policy in deny.toml.
deny:
    cargo deny --all-features check advisories
    scripts/check-dalek-exception.sh

# Rust tests for the whole workspace.
test-rust *ARGS:
    cargo test --workspace {{ ARGS }}

# A separate invocation keeps the host's default ONNX feature out of SDK tests.
test-sdk-task-routing:
    cargo test --locked -p mesh-llm-host-runtime --lib --no-default-features --features dynamic-native-runtime native_inference::task::tests

# Console lint, type check, unit tests, and build.
test-ui:
    cd "{{ ui_dir }}" && pnpm install --frozen-lockfile && pnpm run validate

# Real inference through the MeshLLM host on Skippy's CPU runtime.
# `runtime` is a directory of packaged Skippy runtimes; `model` is a GGUF file.
[unix]
smoke runtime model:
    @scripts/ci-smoke-test.sh "{{ runtime }}" "{{ model }}"

# The tests that call into a native runtime, which `test-rust` leaves ignored.
# `runtime` is a directory of packaged Skippy runtimes.
[unix]
test-with-runtime runtime *ARGS:
    SKIPPY_NATIVE_RUNTIME_BUNDLE_DIR="$(cd "{{ runtime }}" && pwd -P)" cargo test -p mesh-llm-system --features dynamic-native-runtime --lib test_skippy_backend {{ ARGS }} -- --ignored

# Everything a pull request must pass, except the smoke (it needs a runtime and a model).
test-all: lint test-rust test-ui

# Build and run the synthetic-runtime unit tests plus the live multi-node
# hardware-persona, routing, tool-call, and fault-injection smoke suite.
[unix]
test-sim:
    python3 scripts/tests/sim-cluster-test.py
    cargo test -p mesh-llm-system --features synthetic-runtime --lib hardware::simulated
    cargo test -p mesh-llm-host-runtime --features synthetic-runtime --lib local_synthetic
    just build-sim
    python3 scripts/sim-cluster.py --smoke
