# blood-gpu-lexer

[gpu-lexer](https://github.com/vercel-labs/gpu-lexer), the tiny WebGPU syntax lexer, with its CPU half rewritten in
[Blood](https://github.com/anomalyco/blood) and compiled to WebAssembly.

It was built to answer one question: **does that make it any faster?**

- **Large inputs: yes, modestly.** Warm calls are 6% to 9% faster.
- **Single files of 1 to 101 KB: no.** Warm calls are level, or up to 9% (0.4 ms) slower. The first few calls are faster.
- **Size: larger.** The bundle grows from 25.3 to 29.8 KB with Brotli, or 18%.
- **Output: identical.** Every span matches the original exactly in every test.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/end-to-end-dark.svg">
  <img alt="Bar chart of warm end-to-end time for the original, a JavaScript control and Blood on eight inputs. Blood is 6% to 9% faster on the three largest, and level or slower on the small files where a difference was shown." src="docs/images/end-to-end-light.svg">
</picture>

Apple M4 Pro, Chrome 158, one machine. [All results](docs/results.md) · [How they were measured](docs/benchmarking.md)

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

"Compare with the original" runs gpu-lexer on the same text and checks that the spans are equal.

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

`parse(code)` has gpu-lexer's API and returns the same spans: `type`, `start` and `end` in UTF-16 code units, and
`confidence`.

## How it works

gpu-lexer splits source into parts on the CPU, runs a small neural network over them in WebGPU compute shaders, and
merges the resulting labels into spans on the CPU. Its
[architecture document](https://github.com/vercel-labs/gpu-lexer/blob/1c9faae8bae7ea8a45835cf6409d2160e78fcf64/architecture.md)
explains the model. Here the first and last steps are Blood:

```mermaid
flowchart LR
  A[Source string] -->|one byte per code unit| B[Split and pack features]
  B --> C[Lay out block tree]
  C --> D["gpu-lexer's WGSL shaders"]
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
| Wasm memory, strings in, span objects out | [`src/kernel.js`](src/kernel.js), [`src/spans.js`](src/spans.js) |
| WebGPU calls, batching, chunked readback | [`src/runtime.js`](src/runtime.js), following the original's `gpu.js` |
| WGSL shaders and trained weights | [`vendor/gpu-lexer`](vendor/gpu-lexer), unmodified |

Two details matter for speed:

- **Strings are cheap to hand over.** The original treats every code unit above 127 exactly like `_`, so the source can
  cross into wasm as one byte per code unit. `TextEncoder` writes ASCII straight into wasm memory, about 0.2 ms for 5.6
  million characters, and other text is folded from UTF-8 in place.
- **Features upload without a copy.** Blood writes them into wasm memory back to back, and `writeBuffer` reads them
  from there.

## Why the gain is small

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/breakdown-dark.svg">
  <img alt="Stacked bars for one warm call on ten copies of three.min.js. CPU work before the GPU is 31.4 ms in the original, 25.1 in the JavaScript control and 14.8 in Blood, out of totals of 212.4, 204.5 and 193.8 ms." src="docs/images/breakdown-light.svg">
</picture>

Blood halves the CPU work that holds up the GPU on the largest input, from 31.4 to 14.8 ms. But every version runs the
same shaders, and those take about 180 of the 212 ms. With no CPU work at all, that call would still be only about 16%
faster. Span building got faster too, but seven of its eight chunks already overlapped the GPU.

In single files up to 101 KB, the CPU work before the GPU is 0.03 to 0.7 ms of a 1 to 6 ms call. The rest is mostly one
round trip to the GPU.

**Not all of the gain is Blood.** The JS control is the port with its Blood code swapped for the same algorithm in
JavaScript. On the largest input, about two fifths of the gain comes from the leaner algorithm and host, which
JavaScript could adopt too, and three fifths from Blood.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cpu-preparation-dark.svg">
  <img alt="Bar chart of CPU preparation time. Blood takes 27% to 53% less time than the original on the four largest inputs, and 9% more on the Visual Basic file." src="docs/images/cpu-preparation-light.svg">
</picture>

## Tests

```sh
npm test              # everything below
npm run test:blood    # Blood unit tests
npm run test:kernel   # features, layout, weights and spans against the original's functions
npm run test:browser  # whole spans against the original, in Chrome on the GPU
```

Nothing is compared with a tolerance. The tests cover empty input, CRLF, lone CR, emoji, lone surrogates, non-ASCII
words, 200,000-character words and lines, every ASCII pair, random text, 35 real files in as many languages and up to
ten copies of three.min.js, one at a time and batched, in FP16 and FP32. `PARITY_SOURCES=dir:dir npm run test:kernel`
checks every file under other directories; it has passed on more than 16,000 files (111 million parts).

## Benchmark

```sh
npm run bench              # about 9 minutes; writes bench/results.json, docs/results.md and the charts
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
  shaders, the weights and the design that this follows. Ported from version 0.0.7, commit
  [`1c9faae`](https://github.com/vercel-labs/gpu-lexer/commit/1c9faae8bae7ea8a45835cf6409d2160e78fcf64). There is a
  [live demo](https://gpu-lexer.vercel.app).
- [Blood](https://github.com/anomalyco/blood) by Anomaly: the language, compiler and wasm target.

This project is not affiliated with either.

## License

[MIT](LICENSE). The files in [`vendor/gpu-lexer`](vendor/gpu-lexer), which are also inside the built bundle, are
gpu-lexer's, under [its MIT license](vendor/gpu-lexer/LICENSE). The Blood code and `src/runtime.js` are ported from the
same source.
