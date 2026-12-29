import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const docsSiteDir = path.resolve(scriptDir, "..");
const plugins = (
  await import(pathToFileURL(path.join(docsSiteDir, "data/plugins.js")))
).default;

// The star count is the one number on the site that changes without this
// repository changing, so every surface that states it must render a value
// that is refreshed in the browser: the static homepage ships the committed
// fallback plus the span /assets/github-stars.js updates, and the MDX docs
// use the client-side GitHubStars component.
const readSite = (relativePath) =>
  readFileSync(path.resolve(docsSiteDir, relativePath), "utf8");

const homepage = readSite("public/index.html");
assert.ok(
  homepage.includes("<span data-github-stars>"),
  "static homepage nav must keep the data-github-stars span that github-stars.js refreshes",
);
const starsScript = readSite("public/assets/github-stars.js");
assert.ok(
  starsScript.includes("data-github-stars"),
  "github-stars.js must keep targeting the data-github-stars spans",
);

const exoComparison = readSite("content/integrations/exo-comparison.mdx");
assert.ok(
  exoComparison.includes("<GitHubStars />"),
  "docs-site Exo comparison must render the Mesh star count with <GitHubStars />",
);
assert.ok(
  !/\(\d+(\.\d+)?k? stars\)/.test(exoComparison),
  "docs-site Exo comparison must not hardcode a Mesh star count",
);

// Discovery and installation share one curated release list, including the
// cases where a repository slug is not the installed plugin identifier. The
// plugins page bakes that list at build time from data/plugins.js
// (scripts/sync-public.mjs), so this test guards both the data quality and
// the baked table staying in sync.
const releasedPlugins = plugins.groups.flatMap((group) => group.plugins);
assert.equal(plugins.count, releasedPlugins.length);
assert.ok(plugins.count > 0, "the released plugin directory must not be empty");
assert.match(plugins.checkedOn, /^\d{4}-\d{2}-\d{2}$/);
assert.match(plugins.hostVersion, /^\d+\.\d+\.\d+$/);
for (const field of ["name", "repository"]) {
  assert.equal(new Set(releasedPlugins.map((plugin) => plugin[field])).size, plugins.count, `plugin ${field} values must be unique`);
}
assert.equal(new Set(plugins.groups.map((group) => group.id)).size, plugins.groups.length);
for (const group of plugins.groups) {
  assert.match(group.id, /^[a-z][a-z-]*$/);
  assert.ok(group.plugins.length > 0, `${group.id} must contain published plugins`);
}
const pluginRepoSlug = (repository) =>
  repository.includes("/") ? repository : `Mesh-LLM/${repository}`;

for (const plugin of releasedPlugins) {
  assert.match(plugin.name, /^[a-z0-9]+(?:-[a-z0-9]+)*$/);
  assert.match(
    plugin.repository,
    /^(?:[A-Za-z0-9_.-]+\/)?[a-z0-9]+(?:-[a-z0-9]+)*-plugin$/,
  );
  assert.match(plugin.version, /^v\d+\.\d+\.\d+$/);
  for (const field of ["title", "summary", "platforms"]) {
    assert.ok(plugin[field]?.trim(), `${plugin.name} needs ${field}`);
  }
}
assert.equal(releasedPlugins.find((plugin) => plugin.repository === "ln-payments-plugin")?.name, "pay-lightning");
assert.equal(releasedPlugins.find((plugin) => plugin.repository === "model-price-plugin")?.name, "model-prices");
assert.equal(releasedPlugins.find((plugin) => plugin.repository === "blender-plugin")?.name, "blender-mesh");
assert.equal(releasedPlugins.find((plugin) => plugin.repository === "kleinbem/mesh-distill-plugin")?.name, "mesh-distill");
assert.equal(releasedPlugins.find((plugin) => plugin.repository === "kleinbem/layerstream-plugin")?.name, "layerstream");

const pluginGuide = readSite("content/plugins/index.mdx");
const pluginDirectory = readSite("public/plugins/index.html");
assert.match(pluginGuide, /\| Installed identifier \/ release \| Pinned GitHub reference \|\n\| --- \| --- \|/);
for (const plugin of releasedPlugins) {
  const slug = pluginRepoSlug(plugin.repository);
  const releaseUrl = `https://github.com/${slug}/releases/tag/${plugin.version}`;
  assert.ok(
    pluginGuide.includes(`[\`${plugin.name}\`](https://github.com/${slug}#readme)`),
    `baked plugins table must reference ${plugin.name}`,
  );
  assert.ok(
    pluginGuide.includes(`[${plugin.version}](${releaseUrl})`),
    `baked plugins table must pin ${plugin.name} ${plugin.version}`,
  );
  assert.ok(
    pluginDirectory.includes(`href="${releaseUrl}">${plugin.version} binaries</a>`),
    `plugin directory must link and display ${plugin.name} ${plugin.version}`,
  );
}
assert.ok(
  pluginGuide.includes("### Install a downloaded archive"),
  "archive-install links need a destination",
);
assert.ok(
  pluginGuide.includes("](/plugins/)"),
  "the plugins docs page must link to the /plugins/ directory",
);
assert.ok(
  homepage.includes("/plugins/"),
  "the static homepage must keep linking the /plugins/ directory",
);

console.log("Website data sources checked: GitHub stars, plugin releases, installation guide and Extend entry point.");
