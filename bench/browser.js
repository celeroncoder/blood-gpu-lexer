// Shared by the benchmark and the browser parity test: pinned inputs, a static
// server, and a Chrome whose WebGPU adapter is checked before anything runs.

import { createServer } from "node:http";
import { existsSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

import { launch } from "puppeteer-core";

const root = resolve(fileURLToPath(new URL("../", import.meta.url)));
const cache = process.env.INPUT_CACHE ?? join(homedir(), ".cache/blood-gpu-lexer");
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

/** Download the pinned inputs once and return them by name. */
export async function loadInputs() {
  const urls = JSON.parse(await readFile(new URL("inputs.json", import.meta.url), "utf8"));
  await mkdir(cache, { recursive: true });
  const inputs = {};
  for (const [name, url] of Object.entries(urls)) {
    const path = join(cache, name);
    if (!existsSync(path)) {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
      await writeFile(path, Buffer.from(await response.arrayBuffer()));
    }
    inputs[name] = await readFile(path, "utf8");
  }
  if (inputs["three.min.js"].length !== 555_650) throw new Error("unexpected three.min.js length");
  return inputs;
}

const TYPES = { ".svg": "image/svg+xml", ".html": "text/html", ".js": "text/javascript", ".json": "application/json" };

/**
 * Serve the repository. `?salt=N` changes the widest dispatch from 65,535 workgroups to N, in the
 * shader and in the host alike, so that nothing can reuse compiled pipelines but results stay right.
 * Upstream measures first calls the same way.
 */
export async function serve(port = 0) {
  const server = createServer(async (request, response) => {
    const { pathname, searchParams } = new URL(request.url, "http://localhost");
    const path = resolve(root, `.${pathname}`);
    // Cross-origin isolation gives performance.now() its finest resolution.
    response.setHeader("cross-origin-opener-policy", "same-origin");
    response.setHeader("cross-origin-embedder-policy", "require-corp");
    response.setHeader("cache-control", "no-store");
    response.setHeader("content-type", `${TYPES[extname(path) || ".html"] ?? "application/octet-stream"}; charset=utf-8`);
    if (pathname === "/") return response.end("<!doctype html><title>blood-gpu-lexer</title>");
    try {
      if (!path.startsWith(root + sep)) throw new Error("outside the repository");
      let body = await readFile(path);
      const salt = searchParams.get("salt");
      if (salt) {
        const text = body.toString();
        if (text.split("65535").length !== 3) throw new Error("expected one literal in the shader and one in the host");
        body = text.replaceAll("65535", salt);
      }
      response.end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  await new Promise((done) => server.listen(port, "127.0.0.1", done));
  return { url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() };
}

/** Launch Chrome on `url` and require a hardware adapter. */
export async function openChrome(url) {
  const browser = await launch({ executablePath: chrome, headless: !process.env.HEADED, protocolTimeout: 0 });
  const page = await browser.newPage();
  page.on("pageerror", (error) => console.error(error));
  await page.goto(url);
  return { browser, page };
}

export async function describeAdapter(page) {
  const adapter = await page.evaluate(async () => {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) return null;
    const { vendor, architecture, device, description, isFallbackAdapter } = adapter.info;
    return {
      vendor, architecture, device, description,
      isFallbackAdapter: isFallbackAdapter ?? adapter.isFallbackAdapter,
      f16: adapter.features.has("shader-f16"),
      isolated: crossOriginIsolated,
    };
  });
  if (!adapter || adapter.vendor !== "apple" || adapter.isFallbackAdapter !== false) {
    throw new Error(`not running on the Apple GPU: ${JSON.stringify(adapter)}`);
  }
  return adapter;
}
