# AGENTS.md - Mesh LLM Website and Documentation Site

Project-specific instructions for AI agents working on the public website in
`mesh/docs-site/`.

## Project Overview

- **Framework**: Nextra 4.6 on Next.js 16 (App Router, `output: "export"`) —
  the same public docs framework the Skippy repository uses
  (`Mesh-LLM/skippy/docs-site`). Keep the dependency versions and the overall
  structure aligned with that reference site.
- **Documentation**: MDX pages under `content/`, mounted at `/docs` through
  `contentDirBasePath` in `next.config.mjs`.
- **Marketing pages**: the homepage, the model catalog, the interactive CLI
  explorer, and the crate API reference landing page are static HTML/CSS/JS
  under `public/`. They are hand-maintained source files, not generated
  output; edit them directly.
- **Design System**: dark-first CSS custom properties in
  `public/assets/site.css` and `styles/site.css` (Tailwind layer input);
  tokens in `.impeccable/design.json`; vision in `DESIGN.md` and `PRODUCT.md`.
- **Typography**: Geist Sans font family.

## Build and Deployment Contract

- One `next build` produces the complete site in `out/`: static marketing
  pages, `/docs/**` routes, the Pagefind index, and legacy
  `/docs/pages/*` redirect stubs. The build pipeline is
  `generate:cli` (Cargo) → `build:css` (Tailwind) → `sync:public` (root
  install scripts + generated crate landing) → `next build` → `postbuild`
  (Pagefind + redirects + asset versioning).
- `postbuild` gives root-relative CSS and JavaScript references in the Next
  export SHA-256 filenames. Keep plain paths in `public/`. CI verifies that
  the referenced filenames match the emitted bytes. Next-managed chunks,
  Pagefind assets loaded at runtime, and Rustdoc copied in after this step
  use their own asset paths.
- The Pages build reads the deployed asset manifest and carries forward
  fingerprinted assets for 24 hours after replacement. Rollbacks that use
  this build pipeline also carry assets forward from the live deployment.
  Deploying an older prebuilt artifact uses the files captured in that artifact.
- Edit `content/**`, `app/**`, `components/**`, `public/**`, or
  `mdx-components.tsx`, then rebuild; never hand-edit `out/`.
- `mesh/docs-site/out/` and the generated files listed in
  `mesh/docs-site/.gitignore` are build state.
- `content/reference/skippy-api.mdx` renders the Skippy native C ABI
  reference; treat it as generated upstream content and coordinate Skippy
  documentation changes rather than editing it casually.
- Run all repository tasks through Just:

  ```bash
  just docs-install
  just docs-dev
  just docs-build
  ```

- `just website-build` from the repository root builds this site and merges
  the published crate API docs under `out/crates/`.
- The production custom domain is <https://meshllm.cloud>, deployed to GitHub
  Pages by `website-pages.yml` from this directory's `out/` tree.

## Documentation pages

Every public documentation page must answer these six questions:

1. What is this?
2. Why would I use it?
3. What is the shortest working example?
4. What does Mesh do internally?
5. What commonly goes wrong?
6. Where are the exact options and defaults?

Organize each page so a reader encounters the answers in that order. Put the
shortest copyable example near the beginning, explain behavior and failure
modes after the task is clear, and end with links or tables for the
authoritative commands, settings, accepted values, and defaults.

## MDX conventions

- Frontmatter carries a quoted `title` and `description` for every page.
- Sidebar structure comes from `_meta.ts` files beside the MDX pages.
- Link between pages with absolute site paths ending in `/`
  (for example `/docs/getting-started/`). The legacy Eleventy URLs
  `/docs/pages/<slug>/` redirect through generated stubs; do not add new
  links to the legacy paths.
- Raw HTML is JSX: use `className` (not `class`), self-close void elements
  (for example `<br />`), and use `{/* ... */}` comments instead of
  `<!-- ... -->`.
- Fenced ```mermaid blocks are rendered by Nextra's built-in Mermaid support.
- The Mesh star count in prose uses the `<GitHubStars />` MDX component, never
  a hardcoded number.
- SDK version literals in the SDK pages are bumped by
  `scripts/release-version.sh`; keep them exact.

## Static marketing pages

- The homepage in `public/index.html` is the source of truth. The star count
  and footer version render committed fallbacks and are refreshed in the
  browser by `public/assets/github-stars.js`; never hardcode a stale number
  where that script can refresh it.
- The CLI explorer at `public/cli-explorer/` reads the generated
  `/cli-inventory.js` bootstrap (loaded before its own deferred script). The
  inventory generator invokes Cargo; keep the build ordering in
  `scripts/test-portable.sh` (SDK checks finish before the website build).
- The crate API reference landing page is generated at build time by
  `scripts/sync-public.mjs` from `scripts/published-crates.sh` into the template
  `scripts/crates-landing-template.html`; do not hand-edit
  `public/crates/index.html`.
- Vendored libraries (`anime.min.js`, `d3.min.js`, `lucide.min.js`) live in
  `public/assets/`; never load them from a CDN.
- Animations use Anime.js and must respect `prefers-reduced-motion`.

## Design principles

1. **The One Voice Rule**: Electric Blue (#3b82f6) is the only interactive
   accent color.
2. **Tight Headline Rule**: Display/headline type uses line-height ≤ 1.05 with
   letter-spacing: 0.
3. **Structural Shadow Rule**: Shadows separate layers mechanically, not
   atmospherically.
