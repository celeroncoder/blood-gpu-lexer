// The port with its Blood kernel swapped for the same algorithm in JavaScript.

import { createRuntime } from "../src/runtime.js";
import { createControlKernel } from "./control-kernel.js";
import { HALVES, RANGES, WEIGHTS } from "../build/weights.js";

let runtime;

export async function parse(code) {
  return (runtime ??= createRuntime(createControlKernel, WEIGHTS, HALVES, RANGES)).parse(code);
}
