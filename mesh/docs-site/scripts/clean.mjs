import { rm } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const docsSiteDir = path.resolve(scriptDir, "..");
const repoRoot = path.resolve(docsSiteDir, "../..");

const generatedPaths = [
  // Static export output and Next.js build state.
  "mesh/docs-site/out",
  "mesh/docs-site/.next",
  // Files generated into public/ at build time.
  "mesh/docs-site/public/assets/site.generated.css",
  "mesh/docs-site/public/cli-inventory.js",
  "mesh/docs-site/public/crates",
  "mesh/docs-site/public/install.sh",
  "mesh/docs-site/public/install.ps1",
  "mesh/docs-site/public/setup-mesh",
];

for (const relativePath of generatedPaths) {
  const target = path.resolve(repoRoot, relativePath);
  if (!target.startsWith(`${repoRoot}${path.sep}`)) {
    throw new Error(`Refusing to remove path outside repo root: ${target}`);
  }
  await rm(target, { force: true, recursive: true });
}

console.log("Removed generated docs-site output and public build artifacts.");
