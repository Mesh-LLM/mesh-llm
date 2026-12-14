#!/usr/bin/env node
// Fingerprint script and stylesheet URLs in the Next export. Keep the asset
// beside its source so relative URLs inside CSS and JS still resolve.
import { createHash } from "node:crypto";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse } from "parse5";

const defaultOutput = fileURLToPath(new URL("../out/", import.meta.url));
const localOrigin = "https://static-assets.invalid";
const manifestName = "static-assets.json";
const retainedForMs = 24 * 60 * 60 * 1000;
const assetAttributes = { link: "href", script: "src" };
const hashedAsset = /^(\/[-\w./]+)\.([0-9a-f]{64})(\.(?:css|js))$/;

function hash(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function assetUrl(value) {
  if (!value.startsWith("/") || value.startsWith("//")) return null;
  const url = new URL(value, localOrigin);
  if (url.origin !== localOrigin || /^\/_(next|pagefind)\//.test(url.pathname)) return null;
  if (!/\.(css|js)$/.test(url.pathname)) return null;
  if (!/^\/[-\w./]+$/.test(url.pathname)) throw new Error(`Invalid asset path: ${url.pathname}`);
  return url;
}

function* assetReferences(node) {
  const attributeName = assetAttributes[node.tagName];
  const attribute = node.attrs?.find((entry) => entry.name === attributeName);
  const location = node.sourceCodeLocation?.attrs?.[attributeName];
  const url = attribute && location && assetUrl(attribute.value);
  if (url) yield { attributeName, location, url };
  for (const child of node.childNodes ?? []) yield* assetReferences(child);
  if (node.content) yield* assetReferences(node.content);
}

function* htmlPages(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name !== "_next" && entry.name !== "_pagefind") yield* htmlPages(full);
    } else if (entry.name.endsWith(".html")) {
      yield full;
    }
  }
}

function processHtml(output, check, current) {
  const sources = new Map();
  let rewritten = 0;
  for (const page of htmlPages(output)) {
    const html = readFileSync(page, "utf8");
    const edits = [];
    for (const { attributeName, location, url } of assetReferences(parse(html, { sourceCodeLocationInfo: true }))) {
      const fingerprint = url.pathname.match(hashedAsset);
      const source = fingerprint ? fingerprint[1] + fingerprint[3] : url.pathname;
      if (check && !fingerprint) throw new Error(`${page} references an unversioned asset: ${source}`);
      if (!sources.has(source)) {
        const bytes = readFileSync(path.join(output, source));
        const extension = path.extname(source);
        const version = `${source.slice(0, -extension.length)}.${hash(bytes)}${extension}`;
        sources.set(source, version);
        current.add(version);
        if (check) {
          if (version !== url.pathname) {
            throw new Error(`${page} references ${url.pathname}; expected ${version}`);
          }
          if (!readFileSync(path.join(output, version)).equals(bytes)) {
            throw new Error(`Fingerprint does not match asset bytes: ${version}`);
          }
        } else {
          writeFileSync(path.join(output, version), bytes);
        }
      }
      const version = sources.get(source);
      if (version === url.pathname) continue;
      if (check) throw new Error(`${page} references ${url.pathname}; expected ${version}`);
      const value = (version + url.search + url.hash).replaceAll("&", "&amp;").replaceAll('"', "&quot;");
      edits.push({ ...location, text: `${attributeName}="${value}"` });
    }
    if (edits.length === 0) continue;
    let result = html;
    for (const edit of edits.sort((a, b) => b.startOffset - a.startOffset)) {
      result = result.slice(0, edit.startOffset) + edit.text + result.slice(edit.endOffset);
    }
    writeFileSync(page, result);
    rewritten += edits.length;
  }
  return rewritten;
}

async function retainAssets(origin, output, current, now) {
  const manifestUrl = new URL(`/${manifestName}`, origin);
  manifestUrl.searchParams.set("build", String(now));
  const fetchCurrent = (url) =>
    fetch(url, { redirect: "error", headers: { "Cache-Control": "no-cache" }, signal: AbortSignal.timeout(15_000) });
  const manifest = await fetchCurrent(manifestUrl);
  if (manifest.status === 404) return [];
  if (!manifest.ok) throw new Error(`Cannot read deployed asset manifest: HTTP ${manifest.status}`);

  const retained = [];
  for (const { pathname, keepUntil } of await manifest.json()) {
    const fingerprint = pathname?.match(hashedAsset);
    if (!fingerprint || assetUrl(pathname)?.pathname !== pathname ||
        (keepUntil !== null && !Number.isSafeInteger(keepUntil))) {
      throw new Error("Invalid entry in the deployed asset manifest");
    }
    const expires = keepUntil ?? now + retainedForMs;
    if (expires <= now || current.has(pathname)) continue;
    const response = await fetchCurrent(new URL(pathname, origin));
    if (!response.ok) throw new Error(`Cannot retain ${pathname}: HTTP ${response.status}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    if (hash(bytes) !== fingerprint[2]) throw new Error(`Deployed asset does not match its fingerprint: ${pathname}`);
    const destination = path.join(output, pathname);
    // A new export can omit the directory that originally contained this asset.
    mkdirSync(path.dirname(destination), { recursive: true });
    writeFileSync(destination, bytes);
    retained.push({ pathname, keepUntil: expires });
  }
  return retained;
}

const check = process.argv.includes("--check");
const output = path.resolve(process.env.MESH_WEBSITE_OUTPUT ?? defaultOutput);
const current = new Set();
const changed = processHtml(output, check, current);
if (!check) {
  const now = Date.now();
  const origin = process.env.MESH_WEBSITE_RETAIN_FROM;
  const retained = origin ? await retainAssets(new URL(origin), output, current, now) : [];
  const active = [...current].map((pathname) => ({ pathname, keepUntil: null }));
  writeFileSync(path.join(output, manifestName), JSON.stringify([...active, ...retained]));
}
console.log(`${check ? "Verified" : "Fingerprinted"} ${current.size} assets (${changed} rewritten references).`);
