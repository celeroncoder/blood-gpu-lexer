// WebGPU host for gpu-lexer's shaders. The passes, buffers, bindings and
// readback chunks are the original runtime's (vendor/gpu-lexer/src/gpu.js);
// everything the original computes on the CPU comes from the Blood kernel.

import { createPromotedShader, TREE_ENTRY_POINTS } from "../vendor/gpu-lexer/src/shader.min.generated.js";
import { TREE_HIDDEN_SIZE as HIDDEN_SIZE } from "../vendor/gpu-lexer/src/constants.js";
import { appendSpans, newRun } from "./spans.js";

const MAP_READ = 1;
const COPY_SRC = 4;
const COPY_DST = 8;
const UNIFORM = 64;
const STORAGE = 128;
const MAX_BATCH_PARTS = 16_384;
const CHUNK_MIN_BLOCKS = 4096;

const FEATURES = 0;
const LABELS = 1;
const PARAMS = 2;
const STREAMS = 3;
const BLOCKS = 4;
const LEAF_STATES = 5;
const TREE_UP = 6;
const SCRATCH = 7;
const NEIGHBORS = 8;
const WEIGHT_VALUES = 9;
// One slot for each of up to eight readback chunks.
const READBACK = 10;

// [binding, buffer] for each pipeline, in entry point order.
const BINDINGS = [
  [[0, FEATURES], [2, PARAMS], [9, BLOCKS], [12, NEIGHBORS]],
  [[2, PARAMS], [3, STREAMS], [12, NEIGHBORS]],
  [[0, FEATURES], [2, PARAMS], [3, STREAMS], [4, WEIGHT_VALUES], [9, BLOCKS], [11, SCRATCH], [12, NEIGHBORS]],
  [[2, PARAMS], [3, STREAMS], [11, SCRATCH]],
  [[0, FEATURES], [2, PARAMS], [3, STREAMS], [4, WEIGHT_VALUES], [5, LEAF_STATES], [6, TREE_UP],
    [9, BLOCKS], [11, SCRATCH], [12, NEIGHBORS]],
  [[2, PARAMS], [3, STREAMS], [4, WEIGHT_VALUES], [6, TREE_UP], [11, SCRATCH]],
  [[0, FEATURES], [1, LABELS], [2, PARAMS], [4, WEIGHT_VALUES], [13, WEIGHT_VALUES], [3, STREAMS],
    [5, LEAF_STATES], [9, BLOCKS], [11, SCRATCH]],
];

export function createRuntime(kernel, weightSymbols, weightRanges) {
  const gpu = globalThis.navigator?.gpu;
  let device;
  let useF16;
  let initializing;
  let pipelines;
  let bindGroups;
  const buffers = [];
  const params = new Uint32Array(4);
  // Sources are split into the open batch while the other one is on the GPU.
  const createBatch = () => ({ parts: kernel.createParts(), requests: [] });
  let open = createBatch();
  let idle = createBatch();
  let scheduled = false;
  let flushing = false;

  async function initialize() {
    const adapter = await gpu?.requestAdapter();
    if (!adapter) throw new Error("WebGPU unavailable");
    useF16 = adapter.features.has("shader-f16");
    const requiredLimits = {};
    for (const name of ["maxBufferSize", "maxStorageBufferBindingSize"]) {
      requiredLimits[name] = adapter.limits[name];
    }
    device = await adapter.requestDevice({
      requiredFeatures: useF16 ? ["shader-f16"] : [],
      requiredLimits,
    });
    const module = device.createShaderModule({ code: createPromotedShader(useF16) });
    pipelines = await Promise.all(Array.from(TREE_ENTRY_POINTS, (entryPoint) =>
      device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint } })));
    const weights = kernel.weights(weightSymbols, weightRanges);
    const buffer = device.createBuffer({ size: weights.byteLength, usage: STORAGE | COPY_DST });
    device.queue.writeBuffer(buffer, 0, weights);
    buffers[WEIGHT_VALUES] = { buffer, size: buffer.size, used: buffer.size };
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
    return BINDINGS.map((entries, index) => device.createBindGroup({
      layout: pipelines[index].getBindGroupLayout(0),
      entries: entries.map(([binding, slot]) => ({
        binding, resource: { buffer: buffers[slot].buffer, size: buffers[slot].used },
      })),
    }));
  }

  /** Classify a batch, passing the labels of parts [from, to) to `consume` as they arrive. */
  async function run(parts, counts, consume) {
    await (initializing ??= initialize().catch((error) => {
      initializing = undefined;
      throw error;
    }));
    const partCount = parts.count;
    const streamCount = counts.length;
    const labelBytes = (partCount + 3) & ~3;
    const valueBytes = useF16 ? 2 : 4;
    const { streams, blocks, blockCount, nodeCount } = kernel.layOut(counts);
    // Read now: the scratch region that holds the layout is reused once this function yields.
    const firstPart = (block) => blocks[block * 4];
    const upload = (slot, data) =>
      device.queue.writeBuffer(ensureBuffer(slot, data.byteLength, STORAGE | COPY_DST), 0, data);
    upload(FEATURES, parts.features);
    upload(STREAMS, streams);
    upload(BLOCKS, blocks);
    const labelBuffer = ensureBuffer(LABELS, labelBytes, STORAGE | COPY_SRC | COPY_DST);
    const paramsBuffer = ensureBuffer(PARAMS, 16, UNIFORM | COPY_DST);
    ensureBuffer(LEAF_STATES, partCount * HIDDEN_SIZE * valueBytes, STORAGE);
    ensureBuffer(TREE_UP, nodeCount * HIDDEN_SIZE * valueBytes, STORAGE);
    ensureBuffer(SCRATCH, Math.max(blockCount * HIDDEN_SIZE * 16, nodeCount * HIDDEN_SIZE * 4), STORAGE);
    ensureBuffer(NEIGHBORS, blockCount * 8, STORAGE);
    // A large batch classifies its blocks in up to eight chunks, each with its
    // own readback, so the spans of one chunk are rebuilt while the GPU
    // classifies the next.
    const chunkBlocks = Math.max(CHUNK_MIN_BLOCKS, (blockCount + 7) >> 3);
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
        params.set([streamCount, first, first ? end : blockCount, nodeCount]);
        device.queue.writeBuffer(paramsBuffer, 0, params);
        const encoder = device.createCommandEncoder();
        // The previous chunk has already copied out its share of a boundary word.
        encoder.clearBuffer(labelBuffer, word, bytes);
        pass = encoder.beginComputePass();
        if (!first) {
          [(blockCount + 63) >> 6, streamCount, blockCount, streamCount * 4, blockCount, streamCount]
            .forEach((count, index) => encode(index, count));
        }
        encode(6, end - first);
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

  function parse(source) {
    if (!source.length) return [];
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
