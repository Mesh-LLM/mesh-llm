import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const run = promisify(execFile);
const script = fileURLToPath(new URL("./version-static-assets.mjs", import.meta.url));

async function fixture(t, bytes) {
  const dir = await mkdtemp(path.join(tmpdir(), "mesh-static-assets-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  await writeFile(path.join(dir, "app.js"), bytes);
  await writeFile(
    path.join(dir, "index.html"),
    `<script src='/app.js?mode=dev&amp;target=site'></script><script src="//cdn.invalid/app.js"></script>`,
  );
  return dir;
}

function version(dir, args = [], origin = "") {
  return run(process.execPath, [script, ...args], {
    env: { ...process.env, MESH_WEBSITE_OUTPUT: dir, MESH_WEBSITE_RETAIN_FROM: origin },
  });
}

test("checks hashed bytes and refreshes an old reference if the source changes", async (t) => {
  const output = await fixture(t, "first revision");
  const htmlPath = path.join(output, "index.html");
  await assert.rejects(() => version(output, ["--check"]));
  await version(output);

  const first = await readFile(htmlPath, "utf8");
  const asset = first.match(/src="([^"?]+)\?/)[1];
  assert.match(asset, /^\/app\.[0-9a-f]{64}\.js$/);
  assert.match(first, /\?mode=dev&amp;target=site/);
  assert.match(first, /src="\/\/cdn\.invalid\/app\.js"/);
  await version(output, ["--check"]);
  await version(output);
  assert.equal(await readFile(htmlPath, "utf8"), first);

  await writeFile(path.join(output, "app.js"), "second revision");
  await assert.rejects(() => version(output, ["--check"]), /expected/);
  await version(output);
  const second = await readFile(htmlPath, "utf8");
  const next = second.match(/src="([^"?]+)\?/)[1];
  assert.notEqual(asset, next);
  assert.equal(await readFile(path.join(output, asset), "utf8"), "first revision");
  assert.equal(await readFile(path.join(output, next), "utf8"), "second revision");
  await version(output, ["--check"]);
  await writeFile(path.join(output, next), "unexpected bytes");
  await assert.rejects(() => version(output, ["--check"]), /Fingerprint does not match/);
});

test("a clean export carries forward the currently deployed immutable assets", async (t) => {
  const first = await fixture(t, "first deployment");
  const second = await fixture(t, "second deployment");
  const rollback = await fixture(t, "first deployment");
  await version(first);
  let deployedOutput = first;
  const [{ pathname: deployed }] = JSON.parse(await readFile(path.join(first, "static-assets.json"), "utf8"));
  const server = createServer(async (request, response) => {
    const route = new URL(request.url, "http://localhost").pathname;
    try {
      response.end(await readFile(path.join(deployedOutput, route)));
    } catch {
      response.writeHead(404).end();
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  t.after(() => server.close());

  const origin = `http://127.0.0.1:${server.address().port}`;
  await version(second, [], origin);
  assert.equal(await readFile(path.join(second, deployed), "utf8"), "first deployment");
  const [active, retained] = JSON.parse(await readFile(path.join(second, "static-assets.json"), "utf8"));
  assert.equal(active.keepUntil, null);
  assert.equal(retained.pathname, deployed);
  assert.ok(retained.keepUntil > Date.now());
  await version(second, ["--check"]);

  deployedOutput = second;
  await version(rollback, [], origin);
  assert.equal(await readFile(path.join(rollback, deployed), "utf8"), "first deployment");
  assert.equal(await readFile(path.join(rollback, active.pathname), "utf8"), "second deployment");
  await version(rollback, ["--check"]);
});
