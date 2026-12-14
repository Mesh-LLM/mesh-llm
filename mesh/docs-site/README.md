# Mesh LLM documentation site

The public website and documentation site uses Nextra and Pagefind — the same
docs framework as the Skippy repository — and serves
<https://meshllm.cloud>. The marketing homepage, the model catalog, the
interactive CLI explorer, and the crate API reference landing page ship as
static files under `public/`; the documentation pages are MDX under `content/`
mounted at `/docs`; and the published Rust crate API docs are merged into the
static export by `just crate-docs`.

Run all repository tasks through Just:

```console
just docs-install
just docs-dev
just docs-build
```

`mesh/docs-site/out` is the static production output: one `next build` (plus
the generated CLI inventory, Tailwind CSS, synced root install scripts, the
crate landing, the Pagefind index, and legacy `/docs/pages/*` redirects)
produces the complete, deployable site. `just website-build` from the
repository root also merges the published crate API docs under `out/crates/`.

`just docs-dev` runs one Next.js dev server for the whole site: the static
homepage from `public/` at `/` and the documentation with hot reload at
`/docs`.

Import `docs/native-api.md` from the Skippy commit reported by
`scripts/skippy-pin.sh`. Preserve the Mesh page's frontmatter and copy the
upstream Markdown body into `content/reference/skippy-api.mdx`, adapting any
raw HTML to MDX. Build the docs to check the import. Make changes to the
underlying native API reference in Skippy.

The CLI explorer's `/cli-inventory.js` bootstrap is
generated from the live CLI surface by `scripts/generate-cli-inventory.mjs`
(it invokes Cargo, which is why the website build runs after SDK checks in the
portable gate).
