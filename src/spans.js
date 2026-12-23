import { syntaxClassNames } from "../vendor/gpu-lexer/src/constants.js";

const NO_SPAN = 0xffff_ffff;

/** What a kernel needs to continue merging a source: its open span, and the finished ones. */
export const newRun = () => ({ start: 0, label: NO_SPAN, spans: [] });

/** Append the spans that `pairs` completes. The last pair is open unless `end` closes it. */
export function appendSpans(spans, pairs, end) {
  const last = (pairs.length >> 1) - 1;
  const count = end === undefined ? last : last + 1;
  let at = spans.length;
  // Growing once is faster than pushing.
  spans.length += count;
  for (let index = 0; index < count; index++) {
    const label = pairs[index * 2 + 1];
    spans[at++] = {
      type: syntaxClassNames[label & 15],
      start: pairs[index * 2],
      end: index < last ? pairs[index * 2 + 2] : end,
      confidence: ((label >> 4) + 1) / 16,
    };
  }
}
