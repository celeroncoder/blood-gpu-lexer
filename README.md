# blood-gpu-lexer

[gpu-lexer](https://github.com/vercel-labs/gpu-lexer), the tiny WebGPU syntax lexer, with its CPU half rewritten in
[Blood](https://github.com/anomalyco/blood) and its shaders rewritten to do the same work faster.

- **Speed: 1.2 to 2.3 times as fast** on warm calls, from a 1 KB file to 5.6 million characters. First calls are 1.1 to
  1.8 times as fast.
- **Output: the same but for rounding.** It runs the same network with the same weights. Over 217 million characters
  of real files, 0.005% get another class than in the original, and 69% of the files have no such difference. Among the
  benchmark's inputs the most is 0.05%, or 6 characters of a 13 KB file. Confidence values differ a little more often.
- **Size: larger.** The bundle grows from 25.3 to 30.2 KB with Brotli, or 19%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/end-to-end-dark.svg">
  <img alt="Bar chart of warm end-to-end time for the original, a JavaScript control and Blood on eight inputs. Blood takes 13% to 56% less time than the original, and the control nearly as much less." src="docs/images/end-to-end-light.svg">
</picture>

Apple M4 Pro, Chrome 158, one machine. [All results](docs/results.md) · [How they were measured](docs/benchmarking.md)

**Most of the gain comes from the shaders, not from Blood.** The JS control in the chart has the same shaders with
JavaScript in place of Blood, and it is 1.1 to 2.2 times as fast as the original. Blood takes up to 14% off that, and
nothing measurable on the smallest files.

This is an experiment, not a maintained replacement for gpu-lexer. If you want a syntax lexer, use
[the original](https://github.com/vercel-labs/gpu-lexer).

## Demo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/demo-dark.png">
  <img alt="The demo page: JavaScript source on the left, the same source highlighted from the port's spans on the right." src="docs/images/demo-light.png">
</picture>

```sh
git clone https://github.com/celeroncoder/blood-gpu-lexer && cd blood-gpu-lexer
npm install
npm run demo   # http://127.0.0.1:4180/demo/index.html
```

"Compare with the original" runs gpu-lexer on the same text and counts the characters that get another class.

You need:

- [Blood](https://github.com/anomalyco/blood#readme) 0.0.19, installed in `~/.blood` or on `PATH`
- `wasm-ld`, from `brew install lld`; anywhere else, set `BLOOD_WASM_LD` to its path
- Node 22 or newer
- a browser with WebGPU; the browser test and the benchmark expect Chrome in `/Applications`, or at `CHROME`

Everything here has only been run on macOS on Apple silicon.

## Usage

The package is not on npm. `npm run build` writes a single file, `dist/index.js`, with the wasm, shaders and weights
inside:

```js
import { parse } from "./dist/index.js";

await parse("let x = 1;");
// [{ type: "keyword", start: 0, end: 3, confidence: 1 }, …]
```

`parse(code)` has gpu-lexer's API and returns the same kind of spans: `type`, `start` and `end` in UTF-16 code units, and
`confidence`.

## How it works

gpu-lexer splits source into parts on the CPU, runs a small neural network over them in WebGPU compute shaders, and
merges the resulting labels into spans on the CPU. Its
[architecture document](https://github.com/vercel-labs/gpu-lexer/blob/1c9faae8bae7ea8a45835cf6409d2160e78fcf64/architecture.md)
explains the model. Here the first and last steps are Blood, and the shaders are new:

```mermaid
flowchart LR
  A[Source string] -->|one byte per code unit| B[Split and pack features]
  B --> C[Lay out block tree]
  C --> D["Rewritten WGSL shaders"]
  D -->|"labels, up to 8 chunks"| E[Merge into spans]
  E --> F[Span objects]
  subgraph kernel ["Blood, in wasm"]
    B
    C
    E
  end
```

| Part | Where |
|---|---|
| Splitting source into parts, packing features | [`lexer/scan.blood`](lexer/scan.blood) |
| Block tree layout | [`lexer/layout.blood`](lexer/layout.blood) |
| Merging labels into spans | [`lexer/spans.blood`](lexer/spans.blood) |
| Decoding weights | [`lexer/weights.blood`](lexer/weights.blood) |
| The network, in WGSL | [`src/shader.wgsl`](src/shader.wgsl) |
| Reordering the weights for it, at build time | [`scripts/shader.js`](scripts/shader.js) |
| Wasm memory, strings in, span objects out | [`src/kernel.js`](src/kernel.js), [`src/spans.js`](src/spans.js) |
| WebGPU calls, batching, chunked readback | [`src/runtime.js`](src/runtime.js), following the original's `gpu.js` |
| Trained weights, and the original to compare with | [`vendor/gpu-lexer`](vendor/gpu-lexer), unmodified |

## Where the speed comes from

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/breakdown-dark.svg">
  <img alt="Stacked bars for one warm call on ten copies of three.min.js, with the CPU work before the GPU and the total for the original, the JavaScript control and Blood. Nearly all of the reduction is in the GPU part." src="docs/images/breakdown-light.svg">
</picture>

On the largest input the original spends 31 of 206 ms preparing on the CPU and nearly all the rest on the GPU. So the
shaders are where the time is. They compute the same network, with less work:

- **Four channels at a time.** Weights, embeddings and states are vectors of four, and matrix products use 4 by 4 tiles.
  Each tile is loaded once and applied to two or four parts.
- **No classifier work for whitespace.** The original also skips it, but leaves its threads idle. Here the other parts are
  packed together first, so fewer threads idle.
- **Nothing computed twice.** Two of the original's passes each work out every part's local state. Here one pass does it,
  and keeps it where the leaf of the tree goes later.
- **16-bit storage without 16-bit errors.** The weights are small whole numbers, which 16 bits hold exactly, and are scaled
  after the sums. A running state is updated as `s += gate * (target - s)`, which stores the distance from 1 instead of a
  number close to 1. Storing the latter changed about 0.8% of three.min.js's parts; this changes less than 0.01%.
- **Smaller pipelines.** A browser compiles pipelines in parallel, so the slowest one sets the time of a first call. Eight
  smaller ones compile sooner than the original's seven. Preparing the source and the weights overlaps the compiler.

There is one shader for every device. The original has a variant for devices with `shader-f16`, whose results differ a
little; this one packs 16-bit floats with core WGSL and returns the same spans either way.

On the CPU, two details matter:

- **Strings are cheap to hand over.** The original treats every code unit above 127 exactly like `_`, so the source can
  cross into wasm as one byte per code unit. `TextEncoder` writes ASCII straight into wasm memory, and other text is
  folded from UTF-8 in place.
- **Features upload without a copy.** Blood writes them into wasm memory back to back, and `writeBuffer` reads them
  from there.

The first version of this port kept the original's shaders. It was 6% to 9% faster on large inputs and no faster on small
files, which is what led to rewriting them. It is [commit `3609d8b`](https://github.com/celeroncoder/blood-gpu-lexer/tree/3609d8bdc8c61dd41b8e5f4060edb6280ca900c8).

## Tests

```sh
npm test              # everything below
npm run test:blood    # Blood unit tests
npm run test:kernel   # features, layout, weights and spans against the original's functions
npm run test:browser  # whole calls against the original, in Chrome on the GPU
```

The CPU half is compared bit for bit with the original's functions. The tests cover empty input, CRLF, lone CR, emoji,
lone surrogates, non-ASCII words, 200,000-character words and lines, every ASCII pair, random text and real files.

Whole calls are compared by character, since the shaders round differently:

| Characters that differ | 7,084 real sources (216,843,209) | 346 made up (2,091,676) |
|---|---:|---:|
| In class, port from original | 0.0053% | 0.0081% |
| In class, original from itself without `shader-f16` | 0.0032% | 0.0034% |
| Only in confidence, port from original | 0.15% | 9.8% |
| Only in confidence, original from itself without `shader-f16` | 0.09% | 9.7% |

The rows about the original alone show how much its results vary between devices. The browser test fails if the class
differs in more than 0.02% of the characters of real files or 0.2% of made-up ones, or in more than 0.2% and 20 characters
of any single source. It also requires exactly equal spans from the port and the JS control, from single and
batched calls, and with and without `shader-f16`.

`PARITY_SOURCES=dir:dir` adds every file under other directories to the kernel and browser tests, which is how the 7,084
were reached. By default there are 39.

## Benchmark

```sh
npm run bench              # about 7 minutes; writes bench/results.json, docs/results.md and the charts
npm run bench -- --quick   # about 2 minutes; only prints
```

[docs/benchmarking.md](docs/benchmarking.md) describes the method, its weak points, and the mistakes that were found
and fixed on the way. If your numbers differ, or you find another mistake, please
[open an issue](https://github.com/celeroncoder/blood-gpu-lexer/issues).

## Limits

- Splitting reserves up to 12 bytes of wasm memory per code unit, so a single source should be limited to roughly 300
  million code units. That is calculated, not tested. The original only has WebGPU's buffer limits.
- The wasm module compiles synchronously on the first call. Chrome allows that for a module this small.
- gpu-lexer's separate `lite` model is not ported.
- Blood is pre-alpha, and so is this.

## Credits

- [gpu-lexer](https://github.com/vercel-labs/gpu-lexer) by [Shu Ding](https://x.com/shuding): the idea, the model, the
  weights, and the design and shaders that these are rewritten from. Ported from version 0.0.7, commit
  [`1c9faae`](https://github.com/vercel-labs/gpu-lexer/commit/1c9faae8bae7ea8a45835cf6409d2160e78fcf64). There is a
  [live demo](https://gpu-lexer.vercel.app).
- [Blood](https://github.com/anomalyco/blood) by Anomaly: the language, compiler and wasm target.

This project is not affiliated with either.

## License

[MIT](LICENSE). The files in [`vendor/gpu-lexer`](vendor/gpu-lexer), which are also inside the built bundle, are
gpu-lexer's, under [its MIT license](vendor/gpu-lexer/LICENSE). The Blood code, `src/shader.wgsl` and `src/runtime.js`
are derived from the same source.
