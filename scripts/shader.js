// Writes build/weights.js, the original's weights reordered for the shader's four-channel kernels, and
// build/shader.js, src/shader.wgsl with its constants filled in, minified.

import { readFile, writeFile } from "node:fs/promises";

import { initialize, minify, validate } from "wgslender";
import { WEIGHT_RANGES, WEIGHTS } from "../vendor/gpu-lexer/src/model.runtime.generated.js";

// The original's order (RUNTIME_TENSOR_ORDER in its model-layout.js). Matrices that its shader reads
// down the columns are stored that way; the first and third are in groups of four rows.
const TENSORS = [
  "lexical", "lexicalBias", "hidden", "hiddenBias", "gate", "output", "downSkip", "taps", "downOwn", "mergeLeft",
  "mergeRight", "downRightBias", "mergeRightCross", "mergeBias", "downSibling", "downParentCross", "downOwnCross",
  "downParent", "nearest", "leafBias", "downLeftBias", "mergeLeftCross", "inputBias", "downSiblingCross", "mix",
  "mixBias", "embedding", "input", "gateBias", "outputBias",
];
const tensors = {};
TENSORS.reduce((start, name, index) => {
  const end = start + WEIGHT_RANGES[index * 2];
  tensors[name] = { symbols: WEIGHTS.slice(start, end), scale: WEIGHT_RANGES[index * 2 + 1] };
  return end;
}, 0);

export async function writeModel(directory) {
  const constants = {};
  let symbols = "";

  // 4 by 4 tiles, columns first, so that a tile times four inputs gives four outputs.
  const matrix = (name, outputs, inputs, at) => {
    const { symbols: from, scale } = tensors[name];
    constants[name.toUpperCase()] = `${symbols.length / 16}u`;
    constants[`${name.toUpperCase()}_SCALE`] = Math.fround(scale);
    for (let row = 0; row < outputs; row += 4) {
      for (let column = 0; column < inputs; column++) {
        for (let lane = row; lane < row + 4; lane++) symbols += from[at(lane, column)] ?? "A";
      }
    }
  };
  const byColumn = (rows) => (row, column) => row < rows ? column * rows + row : -1;
  const byFour = (columns) => (row, column) => ((row >> 2) * columns + column) * 4 + (row & 3);
  // The classifier's come first: as the original found, Metal compiles its loop to slower code when an
  // index can reach 4096.
  matrix("hidden", 176, 80, byFour(80));
  matrix("output", 12, 176, byColumn(9));
  matrix("input", 32, 32, byColumn(32));
  matrix("gate", 32, 32, byColumn(32));
  matrix("mix", 32, 64, byColumn(32));
  matrix("lexical", 16, 64, byFour(64));
  constants.EMBEDDING = `${symbols.length / 16}u`;
  constants.EMBEDDING_SCALE = Math.fround(tensors.embedding.scale);
  symbols += tensors.embedding.symbols;
  constants.MATRICES = `${symbols.length / 16}u`;

  // The rest are vectors, scaled when they are decoded. The skip gates come last for their sigmoid.
  const halves = symbols.length;
  const ranges = [];
  const vectors = (constant, ...names) => {
    constants[constant] = `${(symbols.length - halves) / 4}u`;
    for (const name of names) {
      const { symbols: from, scale } = tensors[name];
      const padded = from.padEnd(Math.ceil(from.length / 4) * 4, "A");
      symbols += padded;
      ranges.push(padded.length, scale);
    }
  };
  vectors("TAPS", "taps");
  vectors("NEAREST", "nearest");
  vectors("LEAF_BIAS", "leafBias");
  vectors("INPUT_BIAS", "inputBias");
  vectors("GATE_BIAS", "gateBias");
  vectors("MIX_BIAS", "mixBias");
  vectors("LEXICAL_BIAS", "lexicalBias");
  vectors("HIDDEN_BIAS", "hiddenBias");
  vectors("OUTPUT_BIAS", "outputBias");
  vectors("MERGE", "mergeLeft", "mergeRight", "mergeLeftCross", "mergeRightCross", "mergeBias");
  vectors("DOWN", "downParent", "downOwn", "downSibling", "downParentCross", "downOwnCross", "downSiblingCross",
    "downLeftBias", "downRightBias", "downSkip");
  constants.VECTORS = `${(symbols.length - halves) / 4}u`;

  const half = `alias Half = vec2u;
fn load(v: Half) -> vec4f { return vec4f(unpack2x16float(v.x), unpack2x16float(v.y)); }
fn store(v: vec4f) -> Half { return Half(pack2x16float(v.xy), pack2x16float(v.zw)); }
`;
  const definitions = Object.entries(constants).map(([name, value]) => `const ${name} = ${value};\n`).join("");
  const source = definitions + await readFile(new URL("../src/shader.wgsl", import.meta.url), "utf8");
  await initialize();
  const shrink = (code) => {
    const { code: small, errors } = minify(code, {
      minifyWhitespace: true, minifyIdentifiers: true, minifySyntax: true, treeShaking: true, mangleExternalBindings: true,
    });
    if (errors.length) throw new Error(errors.map(({ message }) => message).join("\n"));
    const { valid, diagnostics } = validate(small);
    if (!valid) throw new Error(diagnostics.map(({ message }) => message).join("\n"));
    return small;
  };
  await writeFile(new URL("shader.js", directory), `export const SHADER = ${JSON.stringify(shrink(half + source))};\n`);
  await writeFile(new URL("weights.js", directory),
    `export const HALVES = ${halves};\nexport const RANGES = ${JSON.stringify(ranges)};\nexport const WEIGHTS = "${symbols}";\n`);
}
