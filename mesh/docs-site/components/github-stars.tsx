"use client";

import { useEffect, useState } from "react";

const FALLBACK_STARS = "3.5k";
const REPO = "Mesh-LLM/mesh-llm";

// Client-side refresh of the Mesh star count, mirroring the behavior of
// mesh-website/src/assets/github-stars.js on the marketing homepage: prose
// states a live number that is corrected in the browser after load.
export function GitHubStars() {
  const [stars, setStars] = useState<string>(FALLBACK_STARS);

  useEffect(() => {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 5000);

    fetch(`https://api.github.com/repos/${REPO}`, {
      headers: { Accept: "application/vnd.github+json" },
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((repo) => {
        const count = repo?.stargazers_count;
        if (typeof count === "number" && Number.isInteger(count) && count >= 0) {
          setStars(
            count < 1000
              ? new Intl.NumberFormat("en-US").format(count)
              : `${new Intl.NumberFormat("en-US", {
                  maximumFractionDigits: count < 10000 ? 1 : 0,
                }).format(count / 1000)}k`,
          );
        }
      })
      .catch(() => {
        // Keep the committed fallback when GitHub is unreachable.
      })
      .finally(() => clearTimeout(timeoutId));

    return () => {
      clearTimeout(timeoutId);
      controller.abort();
    };
  }, []);

  return <span data-github-stars>{stars}</span>;
}
