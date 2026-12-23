// Runs the port, the benchmark's control and the original in Chrome on the GPU.
//
// The port and the control must agree exactly: single and batched, with and without shader-f16. The
// port's shader rounds differently from the original's, so those two are compared by character: they
// may disagree about as rarely as the original does with itself when shader-f16 is missing.

import { describeAdapter, loadInputs, openChrome, serve } from "../bench/browser.js";
import { createRandom, edgeCases, randomSource, sourceFiles } from "./sources.js";

const inputs = await loadInputs();
const three = inputs["three.min.js"];
const random = createRandom(5);
const real = {
  ...inputs,
  "three.min.js, 3 copies": three.repeat(3),
  "three.min.js, 10 copies": three.repeat(10),
  "three.min.js, 3 copies, not ASCII": `/* é 👍 \ud800 */${three.repeat(3)}`,
};
const made = {
  ...edgeCases,
  ...Object.fromEntries(Array.from({ length: 300 }, (_, i) => [`random ${i}`, randomSource(random, 1 + random(2000))])),
};

/** More real files, from PARITY_SOURCES, in groups that fit in one message to the page. */
function* more() {
  let files = [];
  let characters = 0;
  for (const directory of process.env.PARITY_SOURCES?.split(":") ?? []) {
    for (const [path, source] of sourceFiles(directory)) {
      if (!source) continue;
      files.push([path, source]);
      characters += source.length;
      if (characters > 10_000_000) {
        yield files;
        files = [];
        characters = 0;
      }
    }
  }
  if (files.length) yield files;
}

const server = await serve();
const { browser, page } = await openChrome(server.url);
try {
  console.log(await browser.version(), await describeAdapter(page));
  const run = (groups) => page.evaluate(async (groups) => {
    const script = `
      const TYPES = ["plain", "comment", "string", "number", "keyword", "type", "function", "constant", "operator"];
      const check = (value, message) => { if (!value) throw new Error(message); };
      const same = (name, a, b) => {
        check(a.length === b.length, name + ": " + a.length + " spans, not " + b.length);
        for (let i = 0; i < b.length; i++) {
          const x = a[i], y = b[i];
          check(x.type === y.type && x.start === y.start && x.end === y.end && x.confidence === y.confidence,
            name + ", span " + i + ": " + JSON.stringify(x) + " is not " + JSON.stringify(y));
        }
      };
      // The class and confidence of each character, from spans that must cover the source in order.
      const paint = (name, spans, length) => {
        const classes = new Uint8Array(length);
        let at = 0;
        for (const { type, start, end, confidence } of spans) {
          check(start === at && end > start && TYPES.includes(type) && confidence > 0 && confidence <= 1, name + ": bad span");
          classes.fill(TYPES.indexOf(type) | (confidence * 16 - 1) << 4, start, end);
          at = end;
        }
        check(at === length, name + ": spans end early");
        return classes;
      };
      // How many characters differ in class, and how many only in confidence.
      const differences = (a, b) => {
        const counts = [0, 0];
        for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) counts[(a[i] & 15) === (b[i] & 15) ? 1 : 0]++;
        return counts;
      };
      self.onmessage = async ({ data: { groups, origin } }) => {
        try {
          check(!groups.made?.find(([name]) => name === "lone high surrogate")[1].isWellFormed(), "surrogates were lost");
          let withF16 = 0;
          const requestDevice = GPUAdapter.prototype.requestDevice;
          GPUAdapter.prototype.requestDevice = function (options) {
            if (options.requiredFeatures?.includes("shader-f16")) withF16++;
            return requestDevice.call(this, options);
          };
          const load = async (query) => {
            const paths = ["/build/original.js", "/dist/index.js", "/build/control.js"];
            const [original, port, control] = await Promise.all(paths.map((path) => import(origin + path + query)));
            await Promise.all([original, port, control].map(({ parse }) => parse("warm up")));
            return { original: original.parse, port: port.parse, control: control.parse };
          };
          const full = await load("");
          check(withF16 === 1, "only the original should use shader-f16");
          const features = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, "features");
          Object.defineProperty(GPUAdapter.prototype, "features", { get: () => new Set() });
          const plain = await load("?plain");
          Object.defineProperty(GPUAdapter.prototype, "features", features);
          check(withF16 === 1, "shader-f16 was not hidden");

          const report = {};
          for (const [group, entries] of Object.entries(groups)) {
            const totals = report[group] = { sources: 0, characters: 0, port: 0, original: 0, portConfidence: 0, originalConfidence: 0, differing: 0, worst: [] };
            for (const [name, source] of entries) {
              const spans = await full.port(source);
              same(name + ", control", await full.control(source), spans);
              same(name + ", without shader-f16", await plain.port(source), spans);
              const expected = paint(name, await full.original(source), source.length);
              const [wrong, levels] = differences(paint(name, spans, source.length), expected);
              const [own, ownLevels] = differences(paint(name, await plain.original(source), source.length), expected);
              // A few characters may differ in any source, but a fault in one must not hide among the rest.
              check(wrong <= 20 + source.length * 0.002, name + ": " + wrong + " of " + source.length + " characters differ");
              totals.sources++;
              totals.characters += source.length;
              totals.port += wrong;
              totals.original += own;
              totals.portConfidence += levels;
              totals.originalConfidence += ownLevels;
              if (wrong) totals.differing++;
              totals.worst.push([wrong, source.length, name]);
            }
            totals.worst = totals.worst.sort((a, b) => b[0] - a[0]).slice(0, 3).filter(([wrong]) => wrong);
          }

          // One batch from one turn, then calls that arrive while the GPU is busy.
          const small = Object.values(groups).flat().filter(([, source]) => source.length < 300_000).slice(0, 400);
          const late = small.toReversed();
          for (const parse of [full.port, full.control]) {
            const early = small.map(([, source]) => parse(source));
            await early[0];
            await new Promise((done) => setTimeout(done));
            const results = await Promise.all([...early, ...late.map(([, source]) => parse(source))]);
            for (const [i, [name, source]] of [...small, ...late].entries()) same("batched " + name, results[i], await full.port(source));
          }
          report.batched = small.length * 2;
          self.postMessage(report);
        } catch (error) {
          self.postMessage({ error: error?.stack ?? String(error) });
        }
      };`;
    const worker = new Worker(URL.createObjectURL(new Blob([script], { type: "text/javascript" })), { type: "module" });
    try {
      return await new Promise((resolve, reject) => {
        worker.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data);
        worker.onerror = ({ message }) => reject(new Error(message));
        worker.postMessage({ groups, origin: location.origin });
      });
    } finally {
      worker.terminate();
    }
  }, groups);

  const result = await run({ real: Object.entries(real), made: Object.entries(made) });
  for (const files of more()) {
    const { real } = await run({ real: files });
    for (const key of ["sources", "characters", "port", "original", "portConfidence", "originalConfidence", "differing"]) result.real[key] += real[key];
    result.real.worst = [...result.real.worst, ...real.worst].sort((a, b) => b[0] - a[0]).slice(0, 3);
  }
  for (const [group, limit] of [["real", 0.0002], ["made", 0.002]]) {
    const { sources, characters, port, original, portConfidence, originalConfidence, differing, worst } = result[group];
    const share = (count) => `${count} of ${characters} characters (${(count / characters * 100).toFixed(4)}%)`;
    console.log(`${group}, ${sources} sources: the port differs from the original in ${share(port)}; the original from itself without shader-f16 in ${share(original)}`);
    console.log(`  in ${differing} sources; confidence alone in ${share(portConfidence)}, against ${share(originalConfidence)}`);
    for (const [count, length, name] of worst) console.log(`  ${count} of ${length} in ${name}`);
    if (port > characters * limit) throw new Error(`${group}: too many differences from the original`);
  }
} finally {
  await browser.close();
  server.close();
}
