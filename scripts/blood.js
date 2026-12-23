import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const firstExisting = (...paths) => paths.find((path) => existsSync(path));

/** Run the Blood compiler, finding it and wasm-ld where their installers put them. */
export function blood(args) {
  const command = firstExisting(join(homedir(), ".blood/bin/blood")) ?? "blood";
  const linker = process.env.BLOOD_WASM_LD ?? firstExisting(
    "/opt/homebrew/opt/lld/bin/wasm-ld", "/opt/homebrew/opt/lld@22/bin/wasm-ld");
  const { status, error } = spawnSync(command, args, {
    cwd: root,
    stdio: "inherit",
    env: { ...process.env, ...(linker && { BLOOD_WASM_LD: linker }) },
  });
  if (error) throw error;
  if (status) process.exit(status);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) blood(process.argv.slice(2));
