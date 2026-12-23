// Runs the original, the port and the benchmark's control in Chrome on the GPU and requires identical spans: type, start, end and
// confidence, for single and batched calls, with and without shader-f16.

import { describeAdapter, loadInputs, openChrome, serve } from "../bench/browser.js";
import { createRandom, edgeCases, randomSource } from "./sources.js";

const inputs = await loadInputs();
const three = inputs["three.min.js"];
const random = createRandom(5);
const sources = {
  ...edgeCases,
  ...inputs,
  ...Object.fromEntries(Array.from({ length: 300 }, (_, i) => [`random ${i}`, randomSource(random, 1 + random(2000))])),
  "three.min.js, 3 copies": three.repeat(3),
  "three.min.js, 10 copies": three.repeat(10),
  "three.min.js, 3 copies, not ASCII": `/* é 👍 \ud800 */${three.repeat(3)}`,
};

const server = await serve();
const { browser, page } = await openChrome(server.url);
try {
  console.log(await browser.version(), await describeAdapter(page));
  for (const f16 of [true, false]) {
    const result = await page.evaluate(async (entries, f16) => {
      const script = `
        const compare = (name, a, b) => {
          if (a.length !== b.length) throw new Error(name + ": " + a.length + " spans, not " + b.length);
          for (let i = 0; i < b.length; i++) {
            const x = a[i], y = b[i];
            if (x.type !== y.type || x.start !== y.start || x.end !== y.end || x.confidence !== y.confidence) {
              throw new Error(name + ", span " + i + ": " + JSON.stringify(x) + " is not " + JSON.stringify(y));
            }
          }
          if (JSON.stringify(a.slice(0, 100)) !== JSON.stringify(b.slice(0, 100))) throw new Error(name + ": fields");
          return b.length;
        };
        self.onmessage = async ({ data: { entries, f16, origin } }) => {
          try {
            const lone = entries.find(([name]) => name === "lone high surrogate")[1];
            if (lone.isWellFormed()) throw new Error("the lone surrogates did not reach the page");
            let withF16 = 0;
            const requestDevice = GPUAdapter.prototype.requestDevice;
            GPUAdapter.prototype.requestDevice = function (options) {
              if (options.requiredFeatures.includes("shader-f16")) withF16++;
              return requestDevice.call(this, options);
            };
            if (!f16) Object.defineProperty(GPUAdapter.prototype, "features", { get: () => new Set() });
            const original = await import(origin + "/build/original.js");
            const versions = [await import(origin + "/dist/index.js"), await import(origin + "/build/control.js")];
            let spans = 0;
            for (const [name, source] of entries) {
              const expected = await original.parse(source);
              for (const { parse } of versions) spans += compare(name, await parse(source), expected);
            }
            // One batch from one turn, then calls that arrive while the GPU is busy.
            const small = entries.filter(([, source]) => source.length < 300_000);
            const batch = async (parse) => {
              const early = small.map(([, source]) => parse(source));
              await early[0];
              await new Promise((done) => setTimeout(done));
              const late = small.toReversed().map(([, source]) => parse(source));
              return Promise.all([...early, ...late]);
            };
            const expected = await batch(original.parse);
            for (const { parse } of versions) {
              (await batch(parse)).forEach((value, i) => spans += compare("batched " + i, value, expected[i]));
            }
            if (withF16 !== (f16 ? 3 : 0)) throw new Error("wrong shader precision");
            self.postMessage({ spans, sources: entries.length, batched: expected.length });
          } catch (error) {
            self.postMessage({ error: error?.stack ?? String(error) });
          }
        };`;
      const worker = new Worker(URL.createObjectURL(new Blob([script], { type: "text/javascript" })), { type: "module" });
      try {
        return await new Promise((resolve, reject) => {
          worker.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data);
          worker.onerror = ({ message }) => reject(new Error(message));
          worker.postMessage({ entries, f16, origin: location.origin });
        });
      } finally {
        worker.terminate();
      }
    }, Object.entries(sources), f16);
    console.log(f16 ? "f16" : "f32", result, "identical");
  }
} finally {
  await browser.close();
  server.close();
}
