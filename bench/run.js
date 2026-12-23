// Benchmarks three bundles in Chrome and writes bench/results.json:
//   original  upstream's files, unchanged
//   control   the port with its Blood kernel replaced by the same algorithm in JavaScript
//   blood     the port
// Original against Blood says whether the port is faster; control against Blood says whether that is
// because of Blood. docs/benchmarking.md explains the method. Every sample is a fresh worker, and rounds go through all six orders.

import { readFile, writeFile } from "node:fs/promises";
import { cpus, release } from "node:os";
import { brotliCompressSync, constants } from "node:zlib";

import { describeAdapter, loadInputs, openChrome, serve } from "./browser.js";

const quick = process.argv.includes("--quick");
const rounds = (count) => quick ? 6 : count;
const VERSIONS = { original: "/build/original.js", control: "/build/control.js", blood: "/dist/index.js" };
const ORDERS = [[0, 1, 2], [2, 1, 0], [1, 2, 0], [0, 2, 1], [2, 0, 1], [1, 0, 2]]
  .map((order) => order.map((index) => Object.keys(VERSIONS)[index]));

const { "three.min.js": three, ...files } = await loadInputs();
const cases = [
  { name: "10 × three.min.js", sources: [three.repeat(10)], calls: 7 },
  { name: "three.min.js", sources: [three], calls: 12 },
  { name: "35 files at once", sources: Object.values(files), calls: 12 },
  { name: "Prisma, 101 KB", sources: [files["calcom.schema.prisma"]], calls: 25 },
  { name: "Visual Basic, 32 KB", sources: [files["VBAllInOne.vb"]], calls: 25 },
  { name: "CoffeeScript, 13 KB", sources: [files["coffeescript.coffee"]], calls: 25 },
  { name: "TOML, 5 KB", sources: [files["uv.pyproject.toml"]], calls: 25 },
  { name: "GraphQL, 1 KB", sources: [files["kitchen-sink.graphql"]], calls: 25 },
];
const FIRST_CALLS = ["10 × three.min.js", "three.min.js", "CoffeeScript, 13 KB"];

const quantile = (values, q) => {
  const sorted = [...values].sort((a, b) => a - b);
  const at = (sorted.length - 1) * q;
  const low = Math.floor(at);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (at - low);
};
const median = (values) => quantile(values, 0.5);

/** The change in the median from `base` to `values`, with a bootstrap 95% interval. */
function change(base, values) {
  const resample = (list) => median(list.map(() => list[Math.floor(Math.random() * list.length)]));
  const changes = Array.from({ length: 4000 }, () => resample(values) / resample(base) - 1);
  return { median: median(values) / median(base) - 1, interval: [quantile(changes, 0.025), quantile(changes, 0.975)] };
}

function summarize(results, pick) {
  const picked = Object.fromEntries(Object.entries(results).map(([version, list]) => [version, list.map(pick)]));
  const summary = Object.fromEntries(Object.entries(picked).map(([version, samples]) => [version, {
    median: median(samples), p25: quantile(samples, 0.25), p75: quantile(samples, 0.75), samples,
  }]));
  return {
    ...summary,
    bloodVsOriginal: change(picked.original, picked.blood),
    bloodVsControl: change(picked.control, picked.blood),
  };
}

async function alternate(count, sample) {
  const results = Object.fromEntries(Object.keys(VERSIONS).map((version) => [version, []]));
  for (let round = 0; round < count; round++) {
    for (const version of ORDERS[round % ORDERS.length]) results[version].push(await sample(version));
  }
  // Rounding differs slightly from the original's, so its count may too; test/browser.js says by how much.
  const counts = new Set([...results.control, ...results.blood].map(({ count }) => count));
  if (counts.size > 1) throw new Error(`span counts differ: ${[...counts]}`);
  const [spans] = counts;
  if (results.original.some((sample) => Math.abs(sample.count / spans - 1) > 0.001)) throw new Error("the original's spans differ");
  return results;
}

const server = await serve();

async function open() {
  const { browser, page } = await openChrome(server.url);
  await page.evaluate((cases) => {
    globalThis.runWorker = ({ name, ...message }) => new Promise((resolve, reject) => {
      const worker = new Worker("/bench/parse-worker.js", { type: "module" });
      const settle = (done, value) => {
        worker.terminate();
        // Let the GPU process release the worker's device before the next sample.
        setTimeout(() => done(value), 100);
      };
      worker.onmessage = ({ data }) => data.error ? settle(reject, new Error(data.error)) : settle(resolve, data);
      worker.onerror = ({ message }) => settle(reject, new Error(message));
      worker.postMessage({ ...message, sources: cases[name] });
    });
  }, Object.fromEntries(cases.map(({ name, sources }) => [name, sources])));
  return { browser, page, run: (bundle, name, calls) => page.evaluate((message) => runWorker(message), { bundle, name, calls }) };
}

const ms = (value) => value < 100 ? value.toPrecision(3) : value.toFixed(1);
const percent = (value) => `${value > 0 ? "+" : ""}${(value * 100).toFixed(1)}%`;
function printTable(title, rows) {
  console.log(`\n${title}\n\n| Input | Original | JS control | Blood | Blood vs original | Blood vs control |`);
  console.log("|---|---:|---:|---:|---:|---:|");
  for (const [name, row] of Object.entries(rows)) {
    const time = ({ median, p25, p75 }) => `${ms(median)} (${ms(p25)}–${ms(p75)})`;
    const delta = ({ median, interval }) => `${percent(median)} (${interval.map(percent).join(" to ")})`;
    console.log(`| ${name} | ${time(row.original)} | ${time(row.control)} | ${time(row.blood)} | ` +
      `${delta(row.bloodVsOriginal)} | ${delta(row.bloodVsControl)} |`);
  }
}

const chrome = await open();
const environment = {
  date: new Date().toISOString(),
  chrome: await chrome.browser.version(),
  headless: !process.env.HEADED,
  cpu: cpus()[0].model,
  os: `${process.platform} ${release()}`,
  adapter: await describeAdapter(chrome.page),
};
console.log(JSON.stringify(environment, null, 2));

const bundles = {};
for (const [name, path] of Object.entries({ ...VERSIONS, "blood's wasm": "/build/lexer.wasm" })) {
  const contents = await readFile(new URL(`..${path}`, import.meta.url));
  const brotli = brotliCompressSync(contents, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength;
  bundles[name] = { bytes: contents.byteLength, brotli };
}
console.log(bundles);

const report = {
  environment, bundles, inputs: {},
  warm: {}, prepare: {}, spans: {}, secondCall: {},
  firstCall: { cached: {}, compiled: {}, newBrowser: {} },
};

const WARM_UPS = 2;
const steady = (key) => (sample) => median(sample[key].slice(WARM_UPS));
for (const { name, sources, calls } of cases) {
  const results = await alternate(rounds(30), (version) => chrome.run(VERSIONS[version], name, calls));
  report.inputs[name] = {
    characters: sources.reduce((total, { length }) => total + length, 0), spans: results.blood[0].count,
  };
  report.warm[name] = summarize(results, steady("times"));
  report.prepare[name] = summarize(results, steady("prepare"));
  report.spans[name] = summarize(results, steady("spans"));
  report.secondCall[name] = summarize(results, ({ times }) => times[1]);
}
console.log("\nTimes in ms: median (quartiles) over workers. Changes: difference of medians (95% interval).");
printTable("End to end, warm: each worker's median call after two warm-ups", report.warm);
printTable("CPU work before the first GPU submission, in the same calls", report.prepare);
printTable("Span building, in the same calls (overlaps the GPU except for the last chunk)", report.spans);
printTable("End to end, second call of each worker (upstream's method)", report.secondCall);

// A first call includes importing the module, which carries the wasm.
const first = ({ load, times }) => load + times[0];
// macOS keeps compiled shaders across browser profiles, so a run must not repeat an earlier run's salts.
let salt = 65_534 - Math.floor(Math.random() * 25_000);
for (const name of FIRST_CALLS) {
  report.firstCall.cached[name] = summarize(
    await alternate(rounds(30), (version) => chrome.run(VERSIONS[version], name, 1)), first);
  report.firstCall.compiled[name] = summarize(
    await alternate(rounds(30), (version) => chrome.run(`${VERSIONS[version]}?salt=${salt--}`, name, 1)), first);
}
await chrome.browser.close();
for (const name of FIRST_CALLS.slice(1)) {
  report.firstCall.newBrowser[name] = summarize(await alternate(rounds(18), async (version) => {
    const { browser, run } = await open();
    try {
      return await run(VERSIONS[version], name, 1);
    } finally {
      await browser.close();
    }
  }), first);
}
printTable("First call in a new worker, compiled pipelines cached", report.firstCall.cached);
printTable("First call in a new worker, shaders compiled", report.firstCall.compiled);
printTable("First call in a new browser with an empty profile (macOS may still have the shaders cached)", report.firstCall.newBrowser);

server.close();
if (!quick) {
  await writeFile(new URL("results.json", import.meta.url), `${JSON.stringify(report, (_, value) =>
    typeof value === "number" ? Number(value.toFixed(4)) : value)}\n`);
  await import("./report.js");
}
