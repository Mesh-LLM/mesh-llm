import { PHASE_DEVELOPMENT_SERVER } from "next/constants.js";
import nextra from "nextra";

const withNextra = nextra({
  defaultShowCopyCode: true,
  search: {
    codeblocks: false,
  },
  // The Mesh docs live under /docs while the static marketing homepage at
  // meshllm.cloud is served from the merged GitHub Pages artifact, so the
  // Nextra content tree is mounted at the /docs base path.
  contentDirBasePath: "/docs",
});

// GitHub Pages serves directory indexes in production. Next dev needs a
// rewrite for each static page to provide the same URLs.
const staticRoutes = ["/", "/catalog/", "/plugins/", "/showcase/", "/cli-explorer/", "/crates/"];

export default (phase) => withNextra({
  ...(phase === PHASE_DEVELOPMENT_SERVER ? {
    async rewrites() {
      return staticRoutes.map((route) => ({
        source: route,
        destination: `${route}index.html`,
      }));
    },
  } : { output: "export" }),
  agentRules: false,
  trailingSlash: true,
  images: {
    unoptimized: true,
  },
});
