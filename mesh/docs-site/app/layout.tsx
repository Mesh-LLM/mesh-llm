import type { Metadata } from "next";
import { Layout, Navbar } from "nextra-theme-docs";
import { Head } from "nextra/components";
import { getPageMap } from "nextra/page-map";
import "nextra-theme-docs/style.css";
import "./styles.css";
import { GitHubStars } from "../components/github-stars";

export const metadata: Metadata = {
  title: {
    default: "Mesh LLM Docs",
    template: "%s – Mesh LLM Docs",
  },
  description:
    "Install Mesh, run models, join meshes, and connect agents to the Mesh LLM inference network.",
};

const logo = (
  <span className="mesh-brand">
    <img
      className="mesh-brand-mark"
      src="/assets/images/jelly-logo-color.png"
      width="180"
      height="180"
      alt=""
      decoding="async"
    />
    <span className="mesh-brand-name">
      mesh<span>llm</span>
    </span>
  </span>
);

// The GitHub project link carries the live stargazer count, matching the
// marketing homepage navbar.
const projectIcon = (
  <span className="mesh-nav-github">
    <span className="x:sr-only">Mesh LLM on GitHub</span>
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
    >
      <path d="M12 .5C5.7.5.5 5.6.5 12c0 5 3.3 9.3 7.8 10.8.6.1.8-.2.8-.6V20c-3.2.7-3.8-1.4-3.8-1.4-.5-1.3-1.3-1.7-1.3-1.7-1-.7.1-.7.1-.7 1.2.1 1.8 1.2 1.8 1.2 1 1.8 2.8 1.3 3.5 1 .1-.8.4-1.3.7-1.6-2.6-.3-5.3-1.3-5.3-5.7 0-1.3.5-2.3 1.2-3.1-.1-.3-.5-1.5.1-3.1 0 0 1-.3 3.2 1.2.9-.3 1.9-.4 2.9-.4s2 .1 2.9.4c2.2-1.5 3.2-1.2 3.2-1.2.6 1.6.2 2.8.1 3.1.7.8 1.2 1.8 1.2 3.1 0 4.4-2.7 5.3-5.3 5.6.4.4.8 1.1.8 2.2v3.2c0 .3.2.7.8.6 4.5-1.5 7.8-5.8 7.8-10.8C23.5 5.6 18.3.5 12 .5Z" />
    </svg>
    <GitHubStars />
  </span>
);

const navbar = (
  <Navbar
    logo={logo}
    projectLink="https://github.com/Mesh-LLM/mesh-llm"
    projectIcon={projectIcon}
    // The marketing homepage is deployed next to the docs output, so the
    // logo links back to the site root instead of the docs index.
    logoLink="/"
  >
    <a
      className="mesh-nav-link mesh-nav-try"
      href="https://public.meshllm.cloud"
      aria-label="Try the public mesh"
    >
      Public Mesh <span className="mesh-nav-try-cta">Try it ↗</span>
    </a>
    <a className="mesh-nav-link" href="/catalog/">
      Catalog
    </a>
    <a
      className="mesh-nav-link"
      href="https://meshllm.communities.buzz.xyz/invite/v2.Hi6cjyEaXDZxpLKOsEahlaFiS6y3Or6aaxXOrYSa1ss"
    >
      Collaborate on Buzz
    </a>
    <a className="mesh-nav-install" href="/docs/getting-started/installing-mesh/">
      Install
    </a>
  </Navbar>
);

export default async function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  // The /docs route segment wraps the content tree in one folder; unwrap it
  // so the sidebar starts at the sections themselves, like the Skippy docs
  // site, instead of nesting everything under a "Docs" item.
  const pageMap = await getPageMap();
  const sidebarPageMap =
    pageMap.length === 1 && "children" in pageMap[0]
      ? pageMap[0].children
      : pageMap;

  return (
    <html lang="en" dir="ltr" suppressHydrationWarning>
      <Head />
      <body>
        <Layout
          navbar={navbar}
          pageMap={sidebarPageMap}
          docsRepositoryBase="https://github.com/Mesh-LLM/mesh-llm/tree/main/mesh/docs-site"
          editLink="Edit this page on GitHub"
          feedback={{ content: "Question or correction? Open an issue →" }}
        >
          {children}
        </Layout>
      </body>
    </html>
  );
}
