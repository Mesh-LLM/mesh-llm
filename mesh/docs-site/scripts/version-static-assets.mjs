#!/usr/bin/env node
// Appends a content hash to the local stylesheets and scripts that the
// static pages in `out/` load, so a deploy never serves new HTML with a
// cached copy of an old stylesheet or script.
//
// The hand-written pages under `public/` reference assets by plain path
// (`/assets/site.generated.css`). Those URLs never change between deploys
// and are served with a multi-hour cache lifetime, while the HTML expires
// after minutes, so for hours after a style change visitors could get the
// new markup on the old CSS. This rewrites each reference in the built
// output to `/assets/site.generated.css?v=<hash>`, where the hash is taken
// from the file itself: an unchanged file keeps its URL and stays cached.
//
// Only root-relative `.css` and `.js` references to files in `out/` are
// versioned. Next.js (`/_next/`) and Pagefind (`/_pagefind/`) assets are
// fingerprinted by their own tooling and are left alone. A reference to a
// local asset that is missing from `out/` fails the build.
//
// Run automatically after `next build` via the npm postbuild script.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "parse5";

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const siteOutput = path.resolve(scriptDir, "..", "out");

const ASSET_ATTRIBUTES = { link: "href", script: "src" };
const SKIPPED_PREFIXES = ["/_next/", "/_pagefind/"];

const hashes = new Map();
function contentHash(assetPath) {
  if (!hashes.has(assetPath)) {
    const file = path.join(siteOutput, assetPath);
    let bytes;
    try {
      bytes = readFileSync(file);
    } catch {
      throw new Error(`a page references ${assetPath}, which is not in out/`);
    }
    hashes.set(assetPath, createHash("sha256").update(bytes).digest("hex").slice(0, 10));
  }
  return hashes.get(assetPath);
}

// Returns the asset path when `value` names a local stylesheet or script
// that should be versioned, or null otherwise.
function versionableAsset(value) {
  if (!value.startsWith("/") || value.startsWith("//")) return null;
  if (value.includes("?") || value.includes("#")) return null;
  if (SKIPPED_PREFIXES.some((prefix) => value.startsWith(prefix))) return null;
  if (!value.endsWith(".css") && !value.endsWith(".js")) return null;
  return value;
}

function collectEdits(node, edits) {
  const attributeName = ASSET_ATTRIBUTES[node.tagName];
  if (attributeName && node.attrs && node.sourceCodeLocation?.attrs) {
    const attribute = node.attrs.find((attr) => attr.name === attributeName);
    const assetPath = attribute && versionableAsset(attribute.value);
    if (assetPath) {
      const location = node.sourceCodeLocation.attrs[attributeName];
      edits.push({
        start: location.startOffset,
        end: location.endOffset,
        text: `${attributeName}="${assetPath}?v=${contentHash(assetPath)}"`,
      });
    }
  }
  for (const child of node.childNodes ?? []) collectEdits(child, edits);
  if (node.content) collectEdits(node.content, edits);
}

function* htmlPages(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (!entry.name.startsWith("_")) yield* htmlPages(full);
    } else if (entry.name.endsWith(".html")) {
      yield full;
    }
  }
}

let rewrittenPages = 0;
let rewrittenReferences = 0;
for (const page of htmlPages(siteOutput)) {
  const html = readFileSync(page, "utf8");
  const edits = [];
  collectEdits(parse(html, { sourceCodeLocationInfo: true }), edits);
  if (edits.length === 0) continue;

  let rewritten = html;
  for (const edit of edits.sort((a, b) => b.start - a.start)) {
    rewritten = rewritten.slice(0, edit.start) + edit.text + rewritten.slice(edit.end);
  }
  writeFileSync(page, rewritten);
  rewrittenPages += 1;
  rewrittenReferences += edits.length;
}

console.log(
  `Versioned ${rewrittenReferences} asset references to ${hashes.size} files across ${rewrittenPages} pages.`,
);
