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

export default withNextra({
  output: "export",
  trailingSlash: true,
  images: {
    unoptimized: true,
  },
});
