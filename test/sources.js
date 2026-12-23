// Sources for the parity tests: hand-picked edge cases, random text over an
// alphabet that hits every branch of the scanner, and real files.

import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

const long = 200_000;

export const edgeCases = {
  "empty": "",
  "one letter": "a",
  "one space": " ",
  "one symbol": "\\",
  "one newline": "\n",
  "CRLF": "a\r\nb\r\n\r\n c",
  "lone CR": "a\rb\r\r\n\rc",
  "CR at the end": "a\r",
  "CRLF at the end": "a\r\n",
  "LF then CR": "\n\r\n\r",
  "mixed blanks": "\t \v\f a \t\n\t\tb \v",
  "controls and NUL": "\0\x01\x1b[0m\x7f\0a",
  "every ASCII code": String.fromCharCode(...Array(128).keys()),
  "every ASCII pair": Array.from({ length: 128 * 128 }, (_, i) => String.fromCharCode(i >> 7, i & 127)).join(""),
  "every byte-sized code": String.fromCharCode(...Array(256).keys()),
  "known operator pairs": "// /* */ -- => :: </ {{ ${ }} -> ?? ?. <> /// **/ {{{ ???.",
  "Latin-1 words": "café naïve _é é_ ÿ\u0080\u00a0x",
  "Greek, CJK and Hebrew": "λ = αβγ; 変数 = 1 // コメント\nשלום \u200f(עולם)",
  "Unicode spaces and lines": "a\u00a0b\u2028c\u2029d\ufeffe\u3000f",
  "emoji": "const 👍🏽 = '👨‍👩‍👧‍👦'; // 🎉🎉",
  "surrogate pair boundaries": "\u{10000}\u{10ffff}a\u{1f600}",
  "lone high surrogate": "a\ud800b \ud800",
  "lone low surrogate": "\udc00a \udfff\n",
  "reversed surrogates": "x\udc00\ud800y\ud800\ud800\udc00",
  "UTF-8 length boundaries": "\u007f\u0080\u07ff\u0800\uffff\u{10000}",
  "non-ASCII only at the end": `${"ab ".repeat(5000)}é`,
  "word lengths": Array.from({ length: 300 }, (_, i) => "x".repeat(i)).join(" "),
  "blank lengths": Array.from({ length: 300 }, (_, i) => " ".repeat(i)).join("."),
  "one long word": "w".repeat(long),
  "one long non-ASCII word": "ж".repeat(long),
  "one long line": "let a=b+c;".repeat(long / 10),
  "only symbols": "{}();".repeat(long / 5),
  "only newlines": "\n".repeat(long),
  "only CRLF": "\r\n".repeat(long / 2),
};
// Part counts around the 32-part block and power-of-two tree sizes.
for (const parts of [31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 4095 * 32, 4096 * 32, 4096 * 32 + 1]) {
  edgeCases[`${parts} parts`] = ";".repeat(parts);
}

export function createRandom(seed) {
  let state = seed;
  return (limit) => {
    state = Math.imul(state ^ state >>> 15, 0x2c1b3c6d) + 0x9e3779b9 | 0;
    return ((state ^ state >>> 13) >>> 0) % limit;
  };
}

const fragments = [
  "a", "Z", "_", "0", "9", "foo", "Bar1", " ", "  ", "\t", "\v", "\f", "\n", "\r", "\r\n", "\\", "/", "*",
  "-", "=", ">", "<", ":", "{", "}", "$", "?", ".", "\"", "'", "\0", "\x7f", "é", "ß", "\u0800", "漢", "\uffff",
  "👍", "\ud83d", "\udc4d",
];

export function randomSource(random, length) {
  let source = "";
  for (let i = 0; i < length; i++) source += fragments[random(fragments.length)];
  return source;
}

const SKIPPED = new Set([".git", ".blood", "build", "dist"]);

/** Every regular file under `directory`, decoded as UTF-8 whatever it holds. */
export function* sourceFiles(directory, maximumBytes = 4_000_000) {
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) {
      if (!SKIPPED.has(entry.name)) yield* sourceFiles(path, maximumBytes);
    } else if (entry.isFile() && statSync(path).size <= maximumBytes) {
      yield [path, readFileSync(path, "utf8")];
    }
  }
}
