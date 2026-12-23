# Distributed LLM Inference — build & run tasks

mesh_dir := "mesh/crates/mesh-llm"
ui_dir := "mesh/crates/mesh-llm-ui"
# CI resolves this explicitly for dual-layout compatibility. A standalone
# checkout only carries the relocated tree, so use it as the local default.
# The Nextra site that renders the whole public website: the static marketing
# homepage in public/, the documentation content tree, and the merged crate
# API reference. It only exists in the relocated product tree.
docs_dir := "mesh/docs-site"
home_dir := if os_family() == "windows" { env("USERPROFILE") } else { env("HOME") }
xdg_cache_dir := if env("XDG_CACHE_HOME", "") == "" { home_dir / ".cache" } else { env("XDG_CACHE_HOME") }
hf_home := if env("HF_HOME", "") == "" { xdg_cache_dir / "huggingface" } else { env("HF_HOME") }
models_dir := if env("HF_HUB_CACHE", "") == "" { hf_home / "hub" } else { env("HF_HUB_CACHE") }
model := models_dir / "GLM-4.7-Flash-Q4_K_M.gguf"

# Match pinned llama.cpp Apple release builds. The variable is macOS-specific;
# native non-Apple toolchains ignore it, and SDK recipes scope their own targets.
macos_deployment_target := env("MACOSX_DEPLOYMENT_TARGET", "")
export MACOSX_DEPLOYMENT_TARGET := if macos_deployment_target == "" { trim(read(justfile_directory() / "scripts/lib/macos-deployment-target.txt")) } else { macos_deployment_target }

# Bare `just` builds the Skippy runtime, then the MeshLLM host and console.
default: build

import 'just/build.just'

import 'just/release-build.just'

import 'just/mesh.just'

import 'just/release-bundle.just'

import 'just/website-ui.just'

import 'just/ci.just'

import 'just/mesh-client.just'

import 'just/utilities.just'
