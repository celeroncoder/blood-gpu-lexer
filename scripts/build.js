import { copyFile, mkdir, readFile, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { brotliCompressSync, constants } from "node:zlib";

import { build } from "esbuild";
import { blood } from "./blood.js";
import { writeModel } from "./shader.js";

const path = (relative) => fileURLToPath(new URL(`../${relative}`, import.meta.url));

/** Embeds a module as base64 behind a function, so nothing is decoded until the first call. */
export const wasmPlugin = {
  name: "wasm",
  setup(build) {
    build.onLoad({ filter: /\.wasm$/ }, async ({ path }) => ({
      contents: `export default () => Uint8Array.from(atob("${await readFile(path, "base64")}"), (c) => c.charCodeAt(0));`,
      loader: "js",
    }));
  },
};

// The options of the original's packages/core/scripts/build.js.
const bundle = (entry, outfile) => build({
  bundle: true,
  entryPoints: [path(entry)],
  format: "esm",
  minify: true,
  outfile: path(outfile),
  platform: "browser",
  plugins: [wasmPlugin],
  target: ["es2022"],
});

await rm(path("dist"), { recursive: true, force: true });
await mkdir(path("build"), { recursive: true });
await writeModel(new URL("../build/", import.meta.url));
blood(["build", "lexer.root", "-o", "build/lexer.wasm", "--emit", "cdylib",
  "--target", "wasm32-unknown-unknown", "--opt", process.env.LEXER_OPT ?? "z"]);
await bundle("src/index.js", "dist/index.js");
await bundle("vendor/gpu-lexer/src/index.js", "build/original.js");
await bundle("bench/control.js", "build/control.js");
await copyFile(path("src/index.d.ts"), path("dist/index.d.ts"));
await copyFile(path("vendor/gpu-lexer/LICENSE"), path("dist/LICENSE-gpu-lexer"));

for (const file of ["build/original.js", "build/control.js", "dist/index.js", "build/lexer.wasm"]) {
  const contents = await readFile(path(file));
  const compressed = brotliCompressSync(contents, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } });
  console.log(`${file}: ${contents.byteLength} bytes, ${compressed.byteLength} with Brotli`);
}
