// WebGPU host for shader.wgsl. Batching, buffer growth and readback chunks follow the original's
// runtime (vendor/gpu-lexer/src/gpu.js); everything it computes on the CPU comes from the kernel.

import { SHADER } from "../build/shader.js";
import { appendSpans, newRun } from "./spans.js";

const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const UNIFORM = 64;
const STORAGE = 128;
const MAX_BATCH_PARTS = 16_384;
const CHUNK_MIN_BLOCKS = 4096;

// Slots are the shader's binding numbers.
const FEATURES = 0;
const LABELS = 1;
const PARAMS = 2;
const STREAMS = 3;
const BLOCKS = 4;
const MATRICES = 5;
const VECTORS = 6;
const LEAVES = 7;
const UP = 8;
const SCRATCH = 9;
const CONTEXTS = 10;
// One slot for each of up to eight readback chunks.
const READBACK = 11;

const ENTRY_POINTS = {
  localize: [FEATURES, PARAMS, STREAMS, BLOCKS, MATRICES, VECTORS, LEAVES],
  summarize: [PARAMS, BLOCKS, MATRICES, VECTORS, LEAVES, SCRATCH],
  carry: [PARAMS, STREAMS, SCRATCH],
  contextualize: [PARAMS, BLOCKS, MATRICES, VECTORS, LEAVES, SCRATCH],
  root: [PARAMS, STREAMS, BLOCKS, VECTORS, LEAVES, UP],
  span_stream: [PARAMS, STREAMS, VECTORS, UP, SCRATCH],
  descend: [PARAMS, STREAMS, BLOCKS, VECTORS, LEAVES, SCRATCH, CONTEXTS],
  classify: [LABELS, PARAMS, BLOCKS, MATRICES, VECTORS, LEAVES, CONTEXTS],
};

export function createRuntime(createKernel, symbols, halves, ranges) {
  const gpu = globalThis.navigator?.gpu;
  let device;
  let starting;
  let compiling;
  let pipelines;
  let kernel;
  let bindGroups;
  const buffers = [];
  const params = new Uint32Array(4);
  // Sources are split into the open batch while the other one is on the GPU.
  const createBatch = () => ({ parts: kernel.createParts(), requests: [] });
  let open;
  let idle;
  let scheduled = false;
  let flushing = false;

  /** Settles once the shaders are compiling, so that everything else in a first call overlaps that. */
  async function start() {
    if (!device) {
      const adapter = await gpu?.requestAdapter();
      if (!adapter) throw new Error("WebGPU unavailable");
      const requiredLimits = {};
      for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
        requiredLimits[name] = adapter.limits[name];
      }
      device = await adapter.requestDevice({ requiredLimits });
    }
    const module = device.createShaderModule({ code: SHADER });
    compiling = Promise.all(Object.keys(ENTRY_POINTS).map((entryPoint) =>
      device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
    // `run` reports a failure; the next call starts over.
    compiling.catch(() => { starting = undefined; });
    if (kernel) return;
    kernel = createKernel();
    open = createBatch();
    idle = createBatch();
  }

  function uploadWeights() {
    const [matrices, vectors] = kernel.weights(symbols, halves, ranges);
    // The last tensor is only ever used through a sigmoid.
    for (let index = vectors.length - 384; index < vectors.length; index++) {
      vectors[index] = 1 / (1 + Math.exp(-vectors[index]));
    }
    upload(MATRICES, matrices);
    upload(VECTORS, vectors);
  }

  function upload(slot, data) {
    device.queue.writeBuffer(ensureBuffer(slot, data.byteLength, STORAGE | COPY_DST), 0, data);
  }

  function ensureBuffer(slot, minimum, usage) {
    const current = buffers[slot];
    if (current?.size >= minimum) {
      if (minimum > current.used) {
        current.used = minimum;
        bindGroups = undefined;
      }
      return current.buffer;
    }
    current?.buffer.destroy();
    const maximum = device.limits.maxBufferSize;
    if (minimum > maximum) throw new RangeError(`WebGPU buffer limit: ${minimum} > ${maximum}`);
    const size = growCapacity(minimum, maximum);
    const buffer = device.createBuffer({ size, usage });
    buffers[slot] = { buffer, size, used: minimum };
    bindGroups = undefined;
    return buffer;
  }

  function createBindGroups() {
    return Object.values(ENTRY_POINTS).map((slots, index) => device.createBindGroup({
      layout: pipelines[index].getBindGroupLayout(0),
      entries: slots.map((binding) => ({
        binding, resource: { buffer: buffers[binding].buffer, size: buffers[binding].used },
      })),
    }));
  }

  /** Classify a batch, passing the labels of parts [from, to) to `consume` as they arrive. */
  async function run(parts, counts, consume) {
    if (compiling) {
      // Uploading takes a moment too, so do it while the compiler is busy.
      if (!buffers[VECTORS]) uploadWeights();
      pipelines = await compiling;
      compiling = undefined;
    }
    const partCount = parts.count;
    const streamCount = counts.length;
    const labelBytes = (partCount + 3) & ~3;
    const { streams, blocks, blockCount, nodeCount } = kernel.layOut(counts, parts);
    // Read now: the scratch region that holds the layout is reused once this function yields.
    const firstPart = (block) => blocks[block * 8];
    upload(FEATURES, parts.features);
    upload(STREAMS, streams);
    upload(BLOCKS, blocks);
    const labelBuffer = ensureBuffer(LABELS, labelBytes, STORAGE | COPY_SRC | COPY_DST);
    const paramsBuffer = ensureBuffer(PARAMS, 16, UNIFORM | COPY_DST);
    ensureBuffer(LEAVES, partCount * 64, STORAGE);
    ensureBuffer(UP, nodeCount * 64, STORAGE);
    ensureBuffer(SCRATCH, Math.max(blockCount * 512, nodeCount * 128), STORAGE);
    // A large batch classifies its blocks in up to eight chunks, each with its
    // own readback, so the spans of one chunk are rebuilt while the GPU
    // classifies the next.
    const chunkBlocks = Math.max(CHUNK_MIN_BLOCKS, (blockCount + 7) >> 3);
    ensureBuffer(CONTEXTS, Math.min(partCount, chunkBlocks * 32) * 64, STORAGE);
    const chunks = [];
    try {
      const groups = bindGroups ??= createBindGroups();
      let pass;
      const encode = (index, workgroups) => {
        pass.setPipeline(pipelines[index]);
        pass.setBindGroup(0, groups[index]);
        const x = Math.min(65_535, workgroups);
        pass.dispatchWorkgroups(x, Math.ceil(workgroups / x));
      };
      for (let first = 0; first < blockCount; first += chunkBlocks) {
        const end = Math.min(blockCount, first + chunkBlocks);
        const from = firstPart(first);
        const to = end < blockCount ? firstPart(end) : partCount;
        const word = from & ~3;
        const bytes = ((to + 3) & ~3) - word;
        const readBuffer = ensureBuffer(READBACK + chunks.length, bytes, MAP_READ | COPY_DST);
        // The first submission also runs every earlier pass, which needs the
        // whole block count; later chunks stop at their own end.
        params.set([streamCount, first, first ? end : blockCount, from]);
        device.queue.writeBuffer(paramsBuffer, 0, params);
        const encoder = device.createCommandEncoder();
        // The previous chunk has already copied out its share of a boundary word.
        encoder.clearBuffer(labelBuffer, word, bytes);
        pass = encoder.beginComputePass();
        if (!first) {
          [blockCount, blockCount, streamCount * 2, blockCount, blockCount, streamCount].forEach((count, index) => encode(index, count));
        }
        encode(6, end - first);
        encode(7, end - first);
        pass.end();
        encoder.copyBufferToBuffer(labelBuffer, word, readBuffer, 0, bytes);
        device.queue.submit([encoder.finish()]);
        chunks.push([readBuffer, bytes, word, from, to]);
      }
      // Readback buffers are never bound, so allocating one did not stale the groups.
      bindGroups = groups;
      for (const [readBuffer, bytes, word, from, to] of chunks) {
        await readBuffer.mapAsync(MAP_READ);
        consume(new Uint8Array(readBuffer.getMappedRange(0, bytes), from - word, to - from), from, to);
        readBuffer.unmap();
      }
    } finally {
      for (const [readBuffer] of chunks) if (readBuffer.mapState === "mapped") readBuffer.unmap();
    }
  }

  async function parse(source) {
    if (!source.length) return [];
    if (!pipelines) {
      await (starting ??= start().catch((error) => {
        starting = undefined;
        throw error;
      }));
    }
    const count = open.parts.add(source);
    const promise = new Promise((resolve, reject) => {
      open.requests.push({ count, length: source.length, state: newRun(), resolve, reject });
    });
    if (open.parts.count >= MAX_BATCH_PARTS) void flush();
    else schedule();
    return promise;
  }

  function schedule() {
    if (scheduled || flushing) return;
    scheduled = true;
    queueMicrotask(() => void flush());
  }

  async function flush() {
    if (flushing || !open.requests.length) return;
    flushing = true;
    scheduled = false;
    const batch = open;
    open = idle;
    const { parts, requests } = batch;
    try {
      await run(parts, requests.map(({ count }) => count), (labels, from, to) => {
        let start = 0;
        for (const { count, length, state, resolve } of requests) {
          const first = Math.max(from, start);
          const last = Math.min(to, start + count);
          if (first < last) {
            const pairs = parts.merge(labels.subarray(first - from, last - from), first, state);
            const done = last === start + count;
            appendSpans(state.spans, pairs, done ? length : undefined);
            if (done) resolve(state.spans);
          }
          start += count;
        }
      });
    } catch (error) {
      for (const { reject } of requests) reject(error);
    } finally {
      parts.clear();
      batch.requests = [];
      idle = batch;
      flushing = false;
      if (open.requests.length) schedule();
    }
  }

  return { parse };
}

// Round up to a sixteenth of the next power of two (at least 256 bytes), as in the original.
function growCapacity(minimum, maximum) {
  const step = Math.max(256, 2 ** (32 - Math.clz32(minimum - 1)) / 16);
  const size = Math.max(256, Math.ceil(minimum / step) * step);
  return size <= maximum ? size : Math.ceil(minimum / 4) * 4;
}
