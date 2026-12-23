// The Blood kernel's algorithm in JavaScript, behind the same interface as src/kernel.js. Like the
// port it scans one byte per code unit, which is a quarter faster here than reading the string.
// Bundled with the port's own host it answers a question the original cannot: how much of a
// difference comes from Blood, and how much from rewriting the code around it.

const WORD = 0;
const SPACE = 1;
const NEWLINE = 2;
const SYMBOL = 3;
const NO_PREVIOUS = 128;
const NO_SPAN = 0xffff_ffff;
const FIRST_CAPACITY = 512;

function classOf(code) {
  if (code >= 97 && code <= 122) return WORD | 1 << 2;
  if (code >= 65 && code <= 90) return WORD | 2 << 2;
  if (code >= 48 && code <= 57) return WORD | 4 << 2;
  if (code === 95) return WORD | 8 << 2;
  if (code === 10 || code === 13) return NEWLINE;
  if (code === 9 || code === 11 || code === 12 || code === 32) return SPACE;
  return SYMBOL;
}

const CLASSES = Uint8Array.from({ length: 128 }, (_, code) => classOf(code));
const PAIRS = new Uint16Array(129 * 128);
for (let left = 0; left < 128; left++) {
  for (let right = 0; right < 128; right++) {
    if (CLASSES[left] === SYMBOL || CLASSES[right] === SYMBOL) {
      PAIRS[left << 7 | right] = 1 + ((left + 1) * 131 ^ right) % 31 << 4;
    }
  }
}
const CODES = "///**/--=>::</{{${}}->???.<>";
for (let index = 0; index < 14; index++) {
  PAIRS[CODES.charCodeAt(index * 2) << 7 | CODES.charCodeAt(index * 2 + 1)] |= index + 1;
}

const encoder = new TextEncoder();

function grow(array, length, keep) {
  const grown = new Uint32Array(length);
  grown.set(array.subarray(0, keep));
  return grown;
}

export function createControlKernel() {
  let text = new Uint8Array();
  let spans = new Uint32Array();
  let layout = new Uint32Array();

  function fold(source) {
    const { length } = source;
    if (text.length < length) text = new Uint8Array(length);
    if (encoder.encodeInto(source, text.subarray(0, length)).read < length) {
      for (let at = 0; at < length; at++) {
        const code = source.charCodeAt(at);
        text[at] = code > 127 ? 95 : code;
      }
    }
  }

  function createParts() {
    let features = new Uint32Array();
    let starts = new Uint32Array();
    let capacity = 0;
    let count = 0;

    function scan(text, length, features, starts) {
      let at = 0;
      let index = count;
      let line = 16;
      let previous = NO_PREVIOUS;
      let pending = 0;
      while (at < length) {
        const from = at;
        const first = text[at++];
        const kindAndShape = CLASSES[first];
        const kind = kindAndShape & 3;
        let flags = line;
        let last = first;
        let packed = kind | first << 5;
        if (kind === WORD) {
          let shape = kindAndShape;
          let hash = Math.imul(2166136261 ^ first, 16777619);
          let second = Math.imul(0x9e3779b9 ^ first, 2246822519);
          while (at < length) {
            const next = text[at];
            const nextClass = CLASSES[next];
            if ((nextClass & 3) !== WORD) break;
            last = next;
            hash = Math.imul(hash ^ next, 16777619);
            second = Math.imul(second ^ next, 2246822519);
            shape |= nextClass;
            at++;
          }
          packed |= (hash & 255) << 19;
          flags |= shape >> 2 | (second & 127) << 15;
          line = 0;
        } else if (kind === SYMBOL) {
          if (first === 92) flags |= 64;
          line = 0;
        } else if (kind === SPACE) {
          if (first === 9) flags |= 32;
          while (at < length) {
            const next = text[at];
            if (CLASSES[next] !== SPACE) break;
            last = next;
            if (last === 9) flags |= 32;
            at++;
          }
        } else {
          if (first === 13 && at < length && text[at] === 10) {
            last = 10;
            at++;
          }
          line = 16;
        }
        const size = at - from;
        const bucket = size > 127 ? 7 : 31 - Math.clz32(size);
        const pair = PAIRS[previous << 7 | first];
        const code = pair & 15;
        const hash = pair >> 4;
        if (index > count) features[index * 2 - 1] = pending | code << 11 | hash << 27;
        features[index * 2] = packed | bucket << 2 | last << 12;
        starts[index] = from;
        pending = flags | code << 7 | hash << 22;
        previous = last;
        index++;
      }
      if (index > count) features[index * 2 - 1] = pending;
      return index - count;
    }

    return {
      get count() { return count; },
      get features() { return features.subarray(0, count * 2); },
      get starts() { return starts.subarray(0, count); },
      clear() { count = 0; },
      add(source) {
        const { length } = source;
        if (count + length > capacity) {
          capacity = Math.max(count + length, capacity * 2, FIRST_CAPACITY);
          features = grow(features, capacity * 2, count * 2);
          starts = grow(starts, capacity, count);
        }
        fold(source);
        const added = scan(text, length, features, starts);
        count += added;
        return added;
      },
      merge(labels, from, run) {
        const { length } = labels;
        if (spans.length < (length + 1) * 2) spans = new Uint32Array((length + 1) * 2);
        const out = spans;
        let at = 0;
        let { start, label } = run;
        for (let index = 0; index < length; index++) {
          const raw = labels[index];
          const next = (raw & 15) > 8 ? raw & 0xf0 : raw;
          if ((next & 15) === (label & 15)) {
            if (next < label) label = next;
          } else {
            if (label !== NO_SPAN) {
              out[at] = start;
              out[at + 1] = label;
              at += 2;
            }
            start = starts[from + index];
            label = next;
          }
        }
        out[at] = start;
        out[at + 1] = label;
        run.start = start;
        run.label = label;
        return out.subarray(0, at + 2);
      },
    };
  }

  function layOut(counts) {
    const streamWords = counts.length * 6;
    const words = streamWords + counts.reduce((total, count) => total + ((count + 31) >> 5), 0) * 4;
    if (layout.length < words) layout = new Uint32Array(words);
    const streams = layout.subarray(0, streamWords);
    const blocks = layout.subarray(streamWords, words);
    let block = 0;
    let node = 0;
    let start = 0;
    for (let stream = 0; stream < counts.length; stream++) {
      const parts = counts[stream];
      const count = (parts + 31) >> 5;
      const power = 1 << 32 - Math.clz32(count - 1);
      const at = stream * 6;
      streams[at] = start;
      streams[at + 1] = parts;
      streams[at + 2] = block;
      streams[at + 3] = count;
      streams[at + 4] = node;
      streams[at + 5] = power;
      for (let index = 0; index < count; index++) {
        const offset = index << 5;
        const to = block * 4;
        blocks[to] = start + offset;
        blocks[to + 1] = Math.min(32, parts - offset);
        blocks[to + 2] = stream;
        blocks[to + 3] = index;
        block++;
      }
      node += power * 2 - 1;
      start += parts;
    }
    return { streams, blocks, blockCount: block, nodeCount: node };
  }

  function weights(symbols, ranges) {
    const out = new Float32Array(symbols.length);
    for (let range = 0, start = 0; range < ranges.length; range += 2) {
      const end = start + ranges[range];
      const scale = ranges[range + 1];
      for (let index = start; index < end; index++) {
        const code = symbols.charCodeAt(index);
        const value = code >= 97 ? code - 71 : code >= 65 && code <= 90 ? code - 65
          : code >= 48 && code <= 57 ? code + 4 : code === 45 ? 62 : 63;
        out[index] = (value >> 1 ^ -(value & 1)) * scale;
      }
      start = end;
    }
    return out;
  }

  return { createParts, layOut, weights };
}
