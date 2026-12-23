// The port with its Blood kernel swapped for the same algorithm in JavaScript.

import { createRuntime } from "../src/runtime.js";
import { createControlKernel } from "./control-kernel.js";
import { WEIGHT_RANGES, WEIGHTS } from "../vendor/gpu-lexer/src/model.runtime.generated.js";

let runtime;

export async function parse(code) {
  return (runtime ??= createRuntime(createControlKernel(), WEIGHTS, WEIGHT_RANGES)).parse(code);
}
