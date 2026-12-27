#!/usr/bin/env node
// Generates static redirect stubs for the legacy `/docs/pages/<slug>/`
// URLs published by the previous Eleventy docs site. Each stub is a tiny
// HTML page that forwards to the canonical Nextra route with a meta
// refresh, a canonical link, and client-side hash forwarding so anchors
// like `/docs/pages/runtime-lifecycle/#runtime-modes` keep working.
//
// Run automatically after `next build` via the npm postbuild script.
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "parse5";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const docsSiteDir = path.resolve(scriptDir, "..");
const siteOutput = path.join(docsSiteDir, "out");
const outputRoot = path.join(siteOutput, "docs", "pages");

// Legacy Eleventy slug -> canonical Nextra route.
// Keep in sync with the content tree under mesh/docs-site/content.
const redirects = {
  quickstart: "/docs/getting-started/",
  "installing-mesh": "/docs/getting-started/installing-mesh/",
  "installing-macos": "/docs/getting-started/installing-macos/",
  "installing-linux": "/docs/getting-started/installing-linux/",
  "installing-windows": "/docs/getting-started/installing-windows/",
  "updating-mesh": "/docs/getting-started/updating-mesh/",

  "config-toml": "/docs/configuration/",
  "config-defaults": "/docs/configuration/config-defaults/",
  "config-models": "/docs/configuration/config-models/",
  "config-reference": "/docs/configuration/config-reference/",
  "runtime-lifecycle": "/docs/configuration/runtime-lifecycle/",

  "choose-a-model": "/docs/running-models/",
  "running-large-models": "/docs/running-models/running-large-models/",
  "console-chat": "/docs/running-models/console-chat/",
  "hardware-support": "/docs/running-models/hardware-support/",
  "shared-serving": "/docs/running-models/shared-serving/",

  "openai-compatible-api": "/docs/capabilities/",
  "model-discovery": "/docs/capabilities/model-discovery/",
  "automatic-routing": "/docs/capabilities/automatic-routing/",
  "decisions-api": "/docs/capabilities/decisions-api/",
  "system-one-api": "/docs/capabilities/system-one-api/",
  "kv-caching": "/docs/capabilities/kv-caching/",

  sdk: "/docs/sdks/",
  "sdk-python": "/docs/sdks/sdk-python/",
  "sdk-rust": "/docs/sdks/sdk-rust/",
  "sdk-node": "/docs/sdks/sdk-node/",
  "sdk-kotlin": "/docs/sdks/sdk-kotlin/",
  "sdk-swift": "/docs/sdks/sdk-swift/",

  plugins: "/docs/plugins/",
  "external-model-endpoints": "/docs/plugins/external-model-endpoints/",
  "plugin-architecture": "/docs/plugins/plugin-architecture/",
  "developing-plugins": "/docs/plugins/developing-plugins/",
  "lightning-payments": "/docs/plugins/lightning-payments/",
  "plugin-reference": "/docs/plugins/plugin-reference/",

  "public-mesh": "/docs/meshes/",
  "private-meshes": "/docs/meshes/private-meshes/",
  "private-routing": "/docs/meshes/private-routing/",
  "publish-mesh": "/docs/meshes/publish-mesh/",

  architecture: "/docs/architecture/",
  "model-package-spec": "/docs/architecture/model-package-spec/",

  "certifying-model-families": "/docs/catalog/certifying-model-families/",
  "contributing-layer-packages": "/docs/catalog/contributing-layer-packages/",

  agents: "/docs/integrations/agents/",
  "exo-comparison": "/docs/integrations/exo-comparison/",

  "api-reference": "/docs/reference/",
  "logging-api": "/docs/reference/logging-api/",
  CLI: "/docs/reference/cli/",
  "skippy-api": "/docs/reference/skippy-api/",
  testing: "/docs/reference/testing/",
  analytics: "/docs/reference/analytics/",

  faq: "/docs/help/faq/",
  troubleshooting: "/docs/help/troubleshooting/",

  // The interactive CLI explorer moved out of /docs onto its own route.
  "cli-explorer": "/cli-explorer/",
};

const escapeHtml = (value) =>
  value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

function textContent(node) {
  return node.value ?? (node.childNodes ?? []).map(textContent).join("");
}

function legacyHeadingAliases(target) {
  const page = path.join(siteOutput, target, "index.html");
  if (!target.startsWith("/docs/") || !existsSync(page)) return {};

  const aliases = Object.create(null);
  const used = new Set();
  function visit(node, inArticle = false) {
    inArticle ||= node.tagName === "article";
    if (inArticle && /^h[1-6]$/.test(node.tagName)) {
      // Match the slugification and duplicate suffixes used by Eleventy.
      const base = textContent(node).trim().toLowerCase()
        .replace(/[^a-z0-9]+/g, "-").replace(/(^-|-$)/g, "");
      let oldId = base;
      for (let suffix = 1; used.has(oldId); suffix++) oldId = `${base}-${suffix}`;
      used.add(oldId);
      const id = node.attrs.find(({ name }) => name === "id")?.value;
      if (id && id !== oldId) aliases[`#${oldId}`] = `#${encodeURIComponent(id)}`;
    }
    for (const child of node.childNodes ?? []) visit(child, inArticle);
  }
  visit(parse(readFileSync(page, "utf8")));
  return aliases;
}

const stub = (target, aliases) => `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Moved: ${escapeHtml(target)}</title>
<link rel="canonical" href="${escapeHtml(target)}">
<noscript><meta http-equiv="refresh" content="0;url=${escapeHtml(target)}"></noscript>
</head>
<body>
<p>This page moved to <a href="${escapeHtml(target)}">${escapeHtml(target)}</a>.</p>
<script>
const aliases = ${JSON.stringify(aliases)};
location.replace(${JSON.stringify(target)} + (aliases[location.hash] ?? location.hash));
</script>
</body>
</html>
`;

rmSync(outputRoot, { recursive: true, force: true });

let count = 0;
for (const [slug, target] of Object.entries(redirects)) {
  const file = path.join(outputRoot, slug, "index.html");
  mkdirSync(path.dirname(file), { recursive: true });
  writeFileSync(file, stub(target, legacyHeadingAliases(target)));
  count += 1;
}

console.log(`Generated ${count} legacy redirect stubs under out/docs/pages/`);
