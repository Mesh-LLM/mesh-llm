import Link from "next/link";

export default function NotFound() {
  return (
    <main className="mesh-not-found">
      {/* The jellyfish stays on as the 404 mascot. */}
      <img
        className="mesh-not-found__mascot"
        src="/assets/images/jelly-logo-color.png"
        width="96"
        height="96"
        alt=""
      />
      <p className="mesh-not-found__eyebrow">404</p>
      <h1>Page not found</h1>
      <p>The documentation may have moved, or the address may be incomplete.</p>
      <Link href="/">Return to the Mesh LLM homepage</Link>
    </main>
  );
}
