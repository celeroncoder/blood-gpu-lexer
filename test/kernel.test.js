// Runs the Blood kernel beside the original's own functions and requires equal output, bit for bit.
// The benchmark's JavaScript control has to pass too, or timing it would mean nothing.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { extname } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { HALVES, RANGES, WEIGHTS } from "../build/weights.js";
import { createControlKernel } from "../bench/control-kernel.js";
import { createKernel } from "../src/kernel.js";
import { appendSpans, newRun } from "../src/spans.js";
import { createTreeLayout } from "../vendor/gpu-lexer/src/gpu.js";
import { prepareTreeSource, releaseTreePrepared } from "../vendor/gpu-lexer/src/prepare-tree.js";
import { spansFromRanges } from "../vendor/gpu-lexer/src/spans.js";
import { createRandom, edgeCases, randomSource, sourceFiles } from "./sources.js";

const kernels = {
  Blood: createKernel(readFileSync(new URL("../build/lexer.wasm", import.meta.url))),
  control: createControlKernel(),
};

const equalBytes = (actual, expected, message) => {
  const view = ({ buffer, byteOffset, byteLength }) => Buffer.from(buffer, byteOffset, byteLength);
  assert.equal(actual.constructor, expected.constructor, message);
  assert.ok(view(actual).equals(view(expected)), message);
};

function randomLabels(random, count, classes) {
  return Uint8Array.from({ length: (count + 3) & ~3 }, () => random(classes) | random(16) << 4);
}

for (const [label, kernel] of Object.entries(kernels)) {
  const parts = kernel.createParts();

  function expectSameParts(source, name) {
    const prepared = prepareTreeSource(source);
    try {
      const [features, ranges, , count] = prepared;
      parts.clear();
      // The runtime never passes an empty source on.
      if (source) assert.equal(parts.add(source), count, `${name}: part count`);
      else assert.equal(count, 0);
      equalBytes(parts.features, features, `${name}: features`);
      const { starts } = parts;
      const actual = new Uint32Array(count * 2);
      for (let i = 0; i < count; i++) {
        actual[i * 2] = starts[i];
        actual[i * 2 + 1] = i + 1 < count ? starts[i + 1] : source.length;
      }
      equalBytes(actual, ranges, `${name}: ranges`);
      return count;
    } finally {
      releaseTreePrepared(prepared);
    }
  }

  test(`${label} splits and packs edge cases like the original`, () => {
    for (const [name, source] of Object.entries(edgeCases)) expectSameParts(source, name);
  });

  test(`${label} splits and packs random text like the original`, () => {
    const random = createRandom(1);
    for (let round = 0; round < 3000; round++) expectSameParts(randomSource(random, 1 + random(400)), `round ${round}`);
  });

  test(`${label} splits and packs real files like the original`, (t) => {
    const directories = process.env.PARITY_SOURCES?.split(":") ?? [fileURLToPath(new URL("../", import.meta.url))];
    const extensions = new Set();
    let files = 0;
    let total = 0;
    for (const directory of directories) {
      for (const [path, source] of sourceFiles(directory)) {
        total += expectSameParts(source, path);
        extensions.add(extname(path));
        files++;
      }
    }
    assert.ok(files > 0);
    t.diagnostic(`${files} files, ${extensions.size} extensions, ${total} parts`);
  });

  test(`${label} splits and packs a large source like the original`, () => {
    const source = readFileSync(new URL("../vendor/gpu-lexer/src/gpu.js", import.meta.url), "utf8").repeat(400);
    assert.ok(expectSameParts(source, "ASCII") > 1_000_000);
    expectSameParts(`${source}é`, "non-ASCII");
  });

  test(`${label} stores a batch back to back, growing without losing parts`, () => {
    const random = createRandom(2);
    const batch = kernel.createParts();
    const sources = Array.from({ length: 200 }, () => randomSource(random, 1 + random(3000)));
    const prepared = sources.map(prepareTreeSource);
    for (const [i, source] of sources.entries()) assert.equal(batch.add(source), prepared[i][3]);
    let at = 0;
    for (const [i, [features, ranges, , count]] of prepared.entries()) {
      equalBytes(batch.features.subarray(at * 2, (at + count) * 2), features, `source ${i}: features`);
      equalBytes(batch.starts.subarray(at, at + count), ranges.filter((_, index) => index % 2 === 0), `source ${i}`);
      at += count;
    }
  });

  test(`${label} lays out the block tree like the original`, () => {
    const random = createRandom(3);
    const batches = [[1], [32], [33], [300, 10], [4096 * 32 + 1], [500_001], Array(2000).fill(1)];
    for (let round = 0; round < 100; round++) {
      batches.push(Array.from({ length: 1 + random(40) }, () => 1 + random(random(4) ? 200 : 40_000)));
    }
    for (const counts of batches) {
      let start = 0;
      const streams = Uint32Array.from(counts.flatMap((count) => [(start += count) - count, count]));
      const [, , metadata, blocks, blockCount, nodeCount] = createTreeLayout(streams);
      // Mostly text, but with long runs of whitespace that leave whole blocks without any.
      const styled = counts.map((count) => {
        const blank = random(3) ? 0 : random(count);
        return Array.from({ length: count }, (_, part) => part >= blank && random(4) > 0);
      });
      const parts = kernel.createParts();
      for (const list of styled) assert.equal(parts.add(list.map((text) => text ? ";" : "\n").join("")), list.length);
      const actual = kernel.layOut(counts, parts);
      assert.equal(actual.blockCount, blockCount);
      assert.equal(actual.nodeCount, nodeCount);
      equalBytes(actual.streams, metadata, "streams");
      let first = 0;
      let at = 0;
      for (const list of styled) {
        const before = [];
        const after = [];
        for (let part = 0, last = 0xffff_ffff; part < list.length; part++) {
          before.push(last);
          if (list[part]) last = first + part;
        }
        for (let part = list.length - 1, next = 0xffff_ffff; part >= 0; part--) {
          after[part] = next;
          if (list[part]) next = first + part;
        }
        for (let part = 0; part < list.length; part += 32, at++) {
          const end = Math.min(part + 32, list.length);
          const mask = list.slice(part, end).reduce((bits, text, bit) => text ? bits | 1 << bit : bits, 0) >>> 0;
          const actualBlock = actual.blocks.subarray(at * 8, at * 8 + 8);
          equalBytes(actualBlock, Uint32Array.of(...blocks.subarray(at * 4, at * 4 + 4), mask, before[part], after[end - 1], 0), "block");
        }
        first += list.length;
      }
      assert.equal(actual.blocks.length, at * 8);
    }
  });

  test(`${label} decodes the weights`, () => {
    const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    const values = Array.from(WEIGHTS + alphabet, (symbol) => {
      const index = alphabet.indexOf(symbol);
      return index % 2 ? -(index + 1) / 2 : index / 2;
    });
    const scales = RANGES.flatMap((value, index) => index % 2 ? Array(RANGES[index - 1]).fill(value) : []);
    const [matrices, vectors] = kernel.weights(WEIGHTS + alphabet, HALVES, [...RANGES, 64, 0.1]).map((view) => view.slice());
    assert.deepEqual([...new Float16Array(matrices.buffer)], values.slice(0, HALVES));
    equalBytes(vectors, Float32Array.from(values.slice(HALVES), (value, index) => value * (scales[index] ?? 0.1)), "vectors");
    const [all] = kernel.weights(alphabet, 64, []).map((view) => view.slice());
    assert.deepEqual([...new Float16Array(all.buffer)], values.slice(-64));
  });

  test(`${label} merges spans like the original, whole and in chunks`, () => {
    const random = createRandom(4);
    const sources = [...Object.values(edgeCases), ...Array.from({ length: 500 }, () => randomSource(random, 1 + random(300)))];
    for (const source of sources) {
      if (!source) continue;
      const prepared = prepareTreeSource(source);
      const [, ranges, , count] = prepared;
      // Few classes make long spans; 16 includes the codes without a name.
      for (const classes of [1, 2, 9, 16]) {
        const labels = randomLabels(random, count, classes);
        const expected = spansFromRanges(ranges, new Uint32Array(labels.buffer), 0, 0, count);
        for (const chunk of [count, 1 + random(count), Math.max(1, count >> 3)]) {
          parts.clear();
          parts.add(source);
          const run = newRun();
          for (let from = 0; from < count; from += chunk) {
            const to = Math.min(count, from + chunk);
            appendSpans(run.spans, parts.merge(labels.subarray(from, to), from, run),
              to === count ? source.length : undefined);
          }
          assert.equal(run.spans.length, expected.length);
          for (let i = 0; i < expected.length; i++) {
            const a = run.spans[i];
            const b = expected[i];
            if (a.type !== b.type || a.start !== b.start || a.end !== b.end || a.confidence !== b.confidence) {
              assert.deepEqual(a, b);
            }
          }
          assert.deepEqual(run.spans.slice(0, 50), expected.slice(0, 50));
        }
      }
      releaseTreePrepared(prepared);
    }
  });
}
