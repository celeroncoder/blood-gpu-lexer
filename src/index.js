import { createKernel } from "./kernel.js";
import { createRuntime } from "./runtime.js";
import wasm from "../build/lexer.wasm";
// Imported last so that the weights end the bundle, as in the original.
import { WEIGHT_RANGES, WEIGHTS } from "../vendor/gpu-lexer/src/model.runtime.generated.js";

let runtime;

export async function parse(code) {
  return (runtime ??= createRuntime(createKernel(wasm()), WEIGHTS, WEIGHT_RANGES)).parse(code);
}
