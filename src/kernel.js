// The boundary to the Blood module. Blood code never allocates: this file owns
// every region of its memory and passes pointers in.

const PAIR_TABLE_LENGTH = 16_512;
const FIRST_CAPACITY = 512;

const encoder = new TextEncoder();

export function createKernel(bytes) {
  const wasm = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
  wasm.__wasm_call_ctors();

  const region = () => ({ at: 0, size: 0 });
  // Text, labels, spans, layouts and weight symbols are all used up before the
  // call that wrote them returns, so they share one region.
  const scratch = region();

  function reserve(target, size, keep = 0) {
    if (size <= target.size) return target.at;
    const at = wasm.blood_alloc(size, 16) >>> 0;
    if (!at) throw new RangeError(`out of WebAssembly memory: ${size} bytes`);
    if (keep) new Uint8Array(wasm.memory.buffer).copyWithin(at, target.at, target.at + keep);
    if (target.at) wasm.blood_free(target.at, target.size);
    target.size = size;
    return target.at = at;
  }

  // Views are made after the last allocation, because growing the memory detaches them.
  const bytesAt = (at, length) => new Uint8Array(wasm.memory.buffer, at, length);
  const wordsAt = (at, length) => new Uint32Array(wasm.memory.buffer, at, length);

  const pairs = reserve(region(), PAIR_TABLE_LENGTH * 2);
  wasm.lexer_init(pairs, PAIR_TABLE_LENGTH);

  /** Parts of one or more sources, stored back to back so that a batch uploads without a copy. */
  function createParts() {
    const features = region();
    const starts = region();
    let capacity = 0;
    let count = 0;

    return {
      get count() { return count; },
      get features() { return wordsAt(features.at, count * 2); },
      get starts() { return wordsAt(starts.at, count); },
      clear() { count = 0; },

      /** Split a source and return its part count. A source never has more parts than code units. */
      add(source) {
        const { length } = source;
        if (count + length > capacity) {
          const next = Math.max(count + length, capacity * 2, FIRST_CAPACITY);
          reserve(features, next * 8, count * 8);
          reserve(starts, next * 4, count * 4);
          capacity = next;
        }
        let text = reserve(scratch, length);
        // One byte per code unit only fits ASCII, so a short read means there is something to fold.
        if (encoder.encodeInto(source, bytesAt(text, length)).read < length) {
          text = reserve(scratch, length * 3);
          wasm.lexer_fold(text, encoder.encodeInto(source, bytesAt(text, length * 3)).written);
        }
        const room = capacity - count;
        const added = wasm.lexer_scan(text, length, pairs, PAIR_TABLE_LENGTH,
          features.at + count * 8, room * 2, starts.at + count * 4, room);
        count += added;
        return added;
      },

      /**
       * Merge the labels of parts [from, from + labels.length) into `run`, the state of the source
       * they belong to, and return [start, label] pairs for the spans they complete. The last pair
       * is still open; it is kept in `run` and only gets an end from the next pair or the source.
       */
      merge(labels, from, run) {
        const { length } = labels;
        const words = (length + 1) * 2;
        const out = reserve(scratch, words * 4 + length);
        bytesAt(out + words * 4, length).set(labels);
        const spans = wordsAt(out, 2 * wasm.lexer_merge(out + words * 4, length,
          starts.at + from * 4, length, run.start, run.label, out, words));
        run.start = spans[spans.length - 2];
        run.label = spans[spans.length - 1];
        return spans;
      },
    };
  }

  /** Lay out the block tree for a batch, given the part count of each of its sources. */
  function layOut(counts) {
    const { length } = counts;
    const room = counts.reduce((total, count) => total + ((count + 31) >> 5), 0) * 4;
    const tree = reserve(scratch, 8 + length * 28 + room * 4);
    const input = tree + 8;
    const streams = input + length * 4;
    const blocks = streams + length * 24;
    wordsAt(input, length).set(counts);
    wasm.lexer_lay_out(input, length, streams, length * 6, blocks, room, tree, 2);
    const [blockCount, nodeCount] = wordsAt(tree, 2);
    return { streams: wordsAt(streams, length * 6), blocks: wordsAt(blocks, room), blockCount, nodeCount };
  }

  /** Expand weight symbols; `ranges` alternates a tensor's length and its scale. */
  function weights(symbols, ranges) {
    const { length } = symbols;
    const out = reserve(scratch, length * 5);
    const text = out + length * 4;
    encoder.encodeInto(symbols, bytesAt(text, length));
    for (let range = 0, at = 0; range < ranges.length; at += ranges[range], range += 2) {
      wasm.lexer_weights(text + at, ranges[range], ranges[range + 1], out + at * 4, ranges[range]);
    }
    return new Float32Array(wasm.memory.buffer, out, length);
  }

  return { createParts, layOut, weights, memory: wasm.memory };
}
