# How the benchmark works

This page describes what was measured, how, and where the method is weak. The numbers are in [results.md](results.md),
the raw samples in [bench/results.json](../bench/results.json), and the code in [bench/](../bench).

- [The question](#the-question)
- [Three versions](#three-versions)
- [Inputs](#inputs)
- [Environment](#environment)
- [What one sample is](#what-one-sample-is)
- [What is measured](#what-is-measured)
- [Statistics](#statistics)
- [Making sure the work is the same](#making-sure-the-work-is-the-same)
- [Mistakes found and fixed](#mistakes-found-and-fixed)
- [Known weaknesses](#known-weaknesses)
- [What was tried for speed and dropped](#what-was-tried-for-speed-and-dropped)
- [Run it yourself](#run-it-yourself)

## The question

gpu-lexer does its CPU work in JavaScript and its inference in WebGPU shaders. This port moves the CPU work to Blood,
compiled to WebAssembly, and rewrites the shaders. So there are two questions:

1. Is the port faster than the original, for someone who calls `parse`?
2. If it is, how much of that is Blood, and how much the rest?

The first needs whole calls of real bundles in a real browser. The second needs a control, because porting code also
means rewriting it.

## Three versions

| Version | What it is | Built from |
|---|---|---|
| Original | gpu-lexer 0.0.7 at commit [`1c9faae`](https://github.com/vercel-labs/gpu-lexer/commit/1c9faae8bae7ea8a45835cf6409d2160e78fcf64), unmodified | [`vendor/gpu-lexer/src`](../vendor/gpu-lexer/src) |
| Blood | The port | [`src`](../src), [`lexer`](../lexer) |
| JS control | The port, with its Blood kernel replaced by the same algorithm in JavaScript | [`src`](../src), [`bench/control-kernel.js`](../bench/control-kernel.js) |

- **Blood against the original** answers the first question.
- **Blood against the control** answers the second. These two share the shaders, the host code, the batching, the span
  objects and the algorithm. They differ in the language of the kernel and in what comes with wasm, such as copying labels in.
- **The control against the original** shows what the rewritten shaders and host gain without Blood. That is most of it.

All three are bundled by the same esbuild version with the same options, copied from gpu-lexer's own build
([`scripts/build.js`](../scripts/build.js)). The original's bundle here is 70,399 bytes, against 70,393 for upstream's own
build of that commit. The code is the same; the minifier picks different names because upstream builds a second entry
beside it.

The wasm is built with `blood build --emit cdylib --target wasm32-unknown-unknown --opt z`. Optimizing for speed with
`--opt 3` was no faster and about 1 KB larger.

## Inputs

| Input | Why |
|---|---|
| 10 × three.min.js (5.6 million characters) | gpu-lexer's own benchmark input. Large enough for eight readback chunks. |
| three.min.js (556,000) | One copy, two chunks. |
| 35 files at once (507,000 in total) | 35 languages in 35 concurrent `parse` calls, as on a page with many code blocks. Exercises batching: each version splits them into more than one GPU batch. |
| Prisma, Visual Basic, CoffeeScript, TOML, GraphQL (101,000 down to 1,000) | Single files of the sizes people highlight. The Visual Basic and CoffeeScript files contain a few non-ASCII characters, which take a slower path in the port. |

The 35 files are the language probes from gpu-lexer's repository. [`bench/inputs.json`](../bench/inputs.json) pins the URL
of every input. They are downloaded once to `~/.cache/blood-gpu-lexer` and are not redistributed here.

## Environment

The published run used:

- Apple M4 Pro with 12 cores and 24 GB, macOS 27.3, on battery power
- Chrome 158.0.8127.108, the installed browser rather than a test build, in headless mode, driven by puppeteer-core
- WebGPU adapter `apple`, `metal-3`, with `shader-f16`

Before anything is timed, the benchmark asks for the adapter's details and stops unless the vendor is Apple and
`isFallbackAdapter` is `false`. A software fallback would measure something else entirely.

Pages are served from `127.0.0.1` with `Cache-Control: no-store`, and with the two headers that make them
cross-origin isolated. Without isolation, Chrome rounds `performance.now()` to 100 µs, too coarse for the small inputs;
with it, the resolution is 5 µs.

## What one sample is

One sample is **one new dedicated worker**. It imports one bundle, calls `parse` a fixed number of times on one input,
reports, and is terminated. A fresh worker has its own JavaScript heap, wasm instance and GPU device, so garbage and
compiled code from one version cannot reach another. There is a 100 ms pause before the next one.

- **Order.** Each round runs all three versions once. Rounds cycle through all six possible orders, so slow drift, such
  as heat, falls on every version equally and no version always runs first.
- **Count.** 30 rounds for each input, and 18 for the test that starts a new browser each time. Both are multiples of
  six, so every order occurs equally often.
- **Calls per worker.** 7 on the largest input, 12 on three.min.js and on the 35 files, 25 on the single files.

Each worker also reports how many spans it got. The run fails if Blood and the control ever disagree, or if either is
more than 0.1% away from the original, whose shaders round differently.

## What is measured

### Whole calls

- **Warm** is each worker's median call after leaving out the first two. This is the steady state that a page reaches
  after a few calls, and it is the headline.
- **Second call** is what gpu-lexer's own benchmark reports: one warm-up, then one measured call. JavaScript and wasm are
  not fully optimized by then, so it says as much about how quickly code warms up as about how fast it gets.
- **First call** includes importing the module, because that is where the port's extra bytes would show. The import is
  from the local machine, so download time is not included.

### First calls and shader caches

Compiling the shaders dominates a first call, unless something has cached them, so first calls are measured three ways:

- **Shaders compiled.** Every sample changes one number in the shader, so that no cache can hold the result. The number is
  the widest dispatch, normally 65,535 workgroups. gpu-lexer's maintainers use the same trick. Here the server changes it
  in the shader and in the host code together, so the output stays correct, and starts each run from a random value,
  because macOS keeps compiled shaders on disk between runs.
- **Compiled shaders cached.** A new worker in a browser that has compiled these shaders before.
- **New browser.** A new Chrome process with an empty profile for every sample. Chrome's own cache is empty, but macOS may
  still have the shaders.

### CPU stages

Stages are timed inside the same calls as everything else, not in separate runs. The worker wraps three WebGPU methods
that every version has to call ([`bench/parse-worker.js`](../bench/parse-worker.js)), so the bundles themselves are not
modified:

- **CPU preparation** runs from the start of the call to the first `queue.submit`. It covers splitting, feature packing,
  tree layout and the upload calls: everything that keeps the GPU waiting. For the 35 files it ends with the first batch,
  which the port submits before it has split the later files, so that row does not compare like with like. Splitting the
  later files while the GPU works is also part of the gain in that input's whole calls.
- **Span building** is the time from each `mapAsync` resolving to the matching `unmap`, added up over the chunks. Both
  runtimes build spans exactly there. On large inputs this overlaps the GPU, which is classifying the next chunk, so
  only the last chunk's share adds to the length of the call.

### Bundle size

The minified bundle, as a single file, compressed with Brotli at quality 11. The port's wasm is inside it as base64, so
nothing is left out.

## Statistics

- Each table shows the **median** over workers. The quartiles beside it show the spread.
- **Changes** compare medians: `blood / original − 1`. Negative is faster.
- The **95% interval** comes from a percentile bootstrap: draw 30 samples with replacement from each version, compare the
  medians, repeat 4,000 times, and take the middle 95%. When it includes zero, this project says that no difference was
  shown, whatever the median says.
- Nothing is discarded as an outlier. [`bench/results.json`](../bench/results.json) has every per-worker sample behind the
  tables, though not the individual calls inside a worker.
- The intervals are not corrected for looking at many inputs at once. With this many rows, expect the odd one to be
  wrong by chance.

## Making sure the work is the same

A faster version that does less, or something else, would prove nothing. Since the shaders differ, equal output can no
longer be exact, so this needs more care than a port that kept them:

- **The same network, with less work.** The weights are the original's, only reordered, and `src/shader.wgsl` evaluates the
  same formulas. It does skip work that the original repeats: every part's local state is computed once instead of in two
  passes, and the CPU finds the nearest text around each block, which took the original two passes on the GPU. More of the
  intermediate values are stored in 16 bits. So the gain is partly faster code and partly fewer operations.
- **Output compared by character.** Over 7,084 real sources with 217 million characters, the port gives 0.0053% of them
  another class than the original, and 0.15% only another confidence. When `shader-f16` is missing, the original differs
  from itself by 0.0032% and 0.09%. So the port is somewhat further from the original than the original's own two variants
  are from each other. The average hides a spread: 4,909 sources have no class difference, while on the benchmark's
  CoffeeScript file it is 0.046%, or 6 characters.
- **The CPU half compared exactly.** `npm test` compares features, starts and tree layout with the original's functions
  byte for byte. The JS control has to pass the same tests, and must return exactly the same spans as Blood.
- **The same service.** Both return the same fields for the same input, with the same batching thresholds and chunk sizes.
- **An independent review.** A separate AI agent audited the first version twice. It then compared these shaders with the
  original's stage by stage, recomputed this run's tables from the raw samples, and looked for bias in either direction. It
  found no difference in the network beyond rounding. The paragraph on skipped work, the spread above and the limit for each
  source in the browser test come from its report.

No comparison was made with labeled source code. The network's own accuracy is about 90% agreement with Shiki, by
gpu-lexer's account, and differences this rare cannot move that noticeably.

## Mistakes found and fixed

These are from the first version of the port, which kept the original's shaders. They all changed numbers, and most of
them had flattered the port.

1. **Stages timed in isolation.** Early stage timings ran each function alone in a loop. They predicted almost twice the
   saving that whole calls showed. Stages are now timed inside real calls.
2. **A cache left out.** The isolated layout timing bypassed the original's layout cache, so the port appeared 90% faster
   at something the original skips on repeated input. Timing real calls fixed that as well.
3. **No control.** Without one, the gain from a leaner algorithm was being credited to Blood.
4. **A handicapped control.** The first control read the source string character by character, while Blood scanned a byte
   copy. Giving the control the same copy made its splitting about 25% faster in Node. The published run uses the faster
   control.
5. **Salted shaders that parsed wrongly.** Changing the number only in the shader, as in upstream's method, gives wrong
   output above 65,535 blocks, which the largest input reaches. It now changes in the host too.
6. **Shaders that were not really new.** The changed numbers repeated from run to run, and macOS had kept the compiled
   results, so "shaders compiled" was partly cached.

## Known weaknesses

- **One machine.** One Mac, one GPU, one browser version. With a slower GPU the CPU share would be smaller, and with a
  slower CPU larger. Nothing here says what happens on Windows, Android or in Safari.
- **Headless.** The browser and GPU are the real ones, but a visible page would share the GPU with the compositor. Set
  `HEADED=1` to measure with a window.
- **The same text over and over.** Repeating one input is kind to branch predictors, and lets the original reuse its
  cached tree layout. The port has no such cache and lays out every call, about 0.07 ms on the largest input.
- **Small files are noisy.** Calls of a few milliseconds depend on how the GPU's clock ramps up. Prisma gains least, and
  its time varied by half between workers in an earlier run.
- **Battery power.** The published run was on battery. The original's times are within a few percent of an earlier run on
  AC power, except for the noisy small files.
- **First calls on large input.** The JS control beats the port there. V8 starts wasm in its quick, unoptimized compiler
  and does not replace the code during a long scan. That explanation fits an experiment in Node with
  `--liftoff-only`, but was not confirmed in Chrome.
- **Tuned on one GPU.** The shaders were written and tuned on the machine that measured them. On other GPUs they should
  compute the same, but how fast is unknown.
- **Memory** was not measured. The port has one more large buffer on the GPU than the original.
- **The author's bias.** The port was optimized; the original was taken as it is. The control is there to expose that.

## What was tried for speed and dropped

These were quick experiments in Node and Chrome whose code is not in this repository, so treat the numbers as rough.
The first three date from the version with the original's shaders.

- **SIMD splitting,** finding part boundaries 16 bytes at a time and hashing four words at once. It matched the original
  exactly, but took 23 ms against 11 ms for the simple loop on the largest input, and added about 1.6 KB.
- **`--opt 3`.** No faster, and about 1 KB larger.
- **Sharing boxed confidence values between spans.** 1 to 2 ms less span building on the largest input, nearly all of it
  hidden behind the GPU, and dependent on V8's internals.
- **16-bit arithmetic in the shaders,** not just storage. Little faster, and it changed about 3% of three.min.js's parts.
- **Storing `1 - gate`** for the running states, as the original's formula suggests. In 16 bits that changed 0.8%.
- **`shader-f16`.** Native 16-bit storage was no faster than packing with core WGSL, so there is only the packed shader.
- **Fewer, larger pipelines.** Five instead of eight were as fast when warm, but a first call on a 13 KB file took 103 ms
  instead of 86.
- **Accumulating products in a matrix** instead of separate vectors. As fast, but slower to compile.

## Run it yourself

```sh
npm install
npm run bench              # the published method, about 7 minutes
npm run bench -- --quick   # 6 rounds instead of 30, prints only
npm run report             # rebuild docs/results.md and the charts from bench/results.json
```

Plug the machine in, close other programs, and leave it alone while it runs.

| Variable | Effect |
|---|---|
| `CHROME` | Path to the browser |
| `HEADED=1` | Show the browser window |
| `INPUT_CACHE` | Where inputs are downloaded to |
| `LEXER_OPT` | Blood's `--opt` level, `z` by default |
| `BLOOD_WASM_LD` | Path to `wasm-ld` |

On a machine without an Apple GPU, change the vendor check in [`bench/browser.js`](../bench/browser.js), and keep the check
for a fallback adapter. To add an input, pin its URL in [`bench/inputs.json`](../bench/inputs.json) and add a line to
`cases` in [`bench/run.js`](../bench/run.js); entries in `inputs.json` also join the 35 files and the browser test.
