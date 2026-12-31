#!/usr/bin/env node
// Syncs repository-owned static assets into public/ and regenerates the
// data-driven docs content before `next build`, so the static export is the
// complete, deployable site:
//
// - root install.sh / install.ps1 / install.md (served at /install.sh,
//   /install.ps1 and /setup-mesh)
// - the crate API reference landing page, generated from the published
//   crate roster from scripts/published-crates.sh (the same source of truth the
//   rustdoc build uses) into scripts/crates-landing-template.html
// - the plugins page release table, regenerated from the curated release
//   data in data/plugins.js into content/plugins/index.mdx
import { execFileSync } from "node:child_process";
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const docsSiteDir = path.resolve(scriptDir, "..");
const repoRoot = path.resolve(docsSiteDir, "../..");
const publicDir = path.join(docsSiteDir, "public");

const copy = (relativeSource, relativeTarget) => {
  const target = path.join(publicDir, relativeTarget);
  mkdirSync(path.dirname(target), { recursive: true });
  copyFileSync(path.join(repoRoot, relativeSource), target);
};

copy("install.sh", "install.sh");
copy("install.ps1", "install.ps1");
copy("install.md", "setup-mesh");

// ── Crate API reference landing page ────────────────────────────────────────
const crateNames = execFileSync("bash", ["scripts/published-crates.sh"], {
  cwd: repoRoot,
  encoding: "utf8",
}).trim().split(/\r?\n/);

if (crateNames.some((name) => !/^[a-z0-9_-]+$/.test(name))) {
  throw new Error("scripts/published-crates.sh did not return a valid published crate roster");
}

const escapeHtml = (value) =>
  value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");

const crateCard = (name) => {
  const rustdocName = escapeHtml(name.replaceAll("-", "_"));
  const escaped = escapeHtml(name);
  return `      <article class="card grid min-w-0 gap-2 rounded-mesh border border-line-soft bg-surface/55 p-[18px] shadow-none">
        <a class="font-mono text-sm font-semibold text-fg hover:text-blue-3" href="/crates/${rustdocName}/index.html">${escaped}</a>
        <div class="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
          <a class="hover:text-blue-3" href="/crates/${rustdocName}/index.html">Current API →</a>
          <a class="external-link hover:text-blue-3" href="https://docs.rs/${escaped}/latest/" target="_blank" rel="noreferrer">docs.rs ↗</a>
        </div>
      </article>`;
};

const template = readFileSync(
  path.join(scriptDir, "crates-landing-template.html"),
  "utf8",
);
const landing = template.replace(
  "      <!-- CRATE CARDS -->",
  crateNames.map(crateCard).join("\n"),
);
if (landing === template) {
  throw new Error("crates landing template is missing the <!-- CRATE CARDS --> marker");
}

const landingPath = path.join(publicDir, "crates/index.html");
rmSync(path.join(publicDir, "crates"), { recursive: true, force: true });
mkdirSync(path.dirname(landingPath), { recursive: true });
writeFileSync(landingPath, landing);

// ── Plugins page release table ──────────────────────────────────────────────
// content/plugins/index.mdx bakes the curated release table from
// data/plugins.js between marker comments. Regenerate that block so edits to
// the curated data reach the docs on the next build.
const plugins = (
  await import(pathToFileURL(path.join(docsSiteDir, "data/plugins.js")))
).default;

const pluginsPagePath = path.join(docsSiteDir, "content/plugins/index.mdx");
const pluginsPage = readFileSync(pluginsPagePath, "utf8");
const startMarker = "{/* PLUGINS:RELEASES:START */}";
const endMarker = "{/* PLUGINS:RELEASES:END */}";
const start = pluginsPage.indexOf(startMarker);
const end = pluginsPage.indexOf(endMarker);
if (start === -1 || end === -1 || end < start) {
  throw new Error("plugins/index.mdx is missing the release table markers");
}

const pluginRepoSlug = (repository) =>
  repository.includes("/") ? repository : `Mesh-LLM/${repository}`;

const rows = [
  "| Installed identifier / release | Pinned GitHub reference |",
  "| --- | --- |",
];
for (const group of plugins.groups) {
  for (const plugin of group.plugins) {
    const slug = pluginRepoSlug(plugin.repository);
    const identifier = `[\`${plugin.name}\`](https://github.com/${slug}#readme)<br />[${plugin.version}](https://github.com/${slug}/releases/tag/${plugin.version})`;
    const reference = plugin.archiveInstall
      ? `[Download archive](#install-a-downloaded-archive)`
      : `\`${slug}@${plugin.version}\``;
    rows.push(`| ${identifier} | ${reference} |`);
  }
}

const regenerated =
  pluginsPage.slice(0, start + startMarker.length) +
  "\n\n" +
  rows.join("\n") +
  "\n\n" +
  pluginsPage.slice(end);
if (regenerated !== pluginsPage) {
  writeFileSync(pluginsPagePath, regenerated);
  console.log("Regenerated the plugins page release table from data/plugins.js.");
} else {
  console.log("Plugins page release table is already current.");
}

// Keep the directory's hand-authored cards while syncing their release links
// and visible version labels from the same roster as the installation guide.
const pluginDirectoryPath = path.join(publicDir, "plugins/index.html");
const pluginDirectory = readFileSync(pluginDirectoryPath, "utf8");
const releasesByRepo = new Map(
  plugins.groups.flatMap((group) =>
    group.plugins.map(({ repository, version }) => [pluginRepoSlug(repository), version]),
  ),
);
const syncedDirectory = pluginDirectory.replace(
  /(href="https:\/\/github\.com\/([A-Za-z0-9_.-]+\/[a-z0-9-]+)\/releases\/tag\/)v[0-9.]+(">)(v[0-9.]+) binaries<\/a>/g,
  (_, url, slug, label) => {
    const version = releasesByRepo.get(slug);
    if (!version) throw new Error(`Unexpected release link for ${slug} in the plugin directory`);
    releasesByRepo.delete(slug);
    return `${url}${version}${label}${version} binaries</a>`;
  },
);
if (releasesByRepo.size) {
  throw new Error(`Missing directory release links for ${[...releasesByRepo.keys()].join(", ")}`);
}
if (syncedDirectory !== pluginDirectory) writeFileSync(pluginDirectoryPath, syncedDirectory);

console.log(`Synced public assets and generated the crate landing (${crateNames.length} crates).`);
